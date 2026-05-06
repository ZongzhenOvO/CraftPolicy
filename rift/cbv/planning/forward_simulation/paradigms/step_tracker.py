#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : step_tracker.py
@Date    : 2025/05/24
'''

import math
import torch, copy, os
from typing import Deque, Dict, List, Optional, Tuple
from collections import deque

from rift.cbv.planning.forward_simulation.feature_builder.history_feature_builder import CIDX, OIDX, HistoryFeatureBuilder
from rift.cbv.planning.forward_simulation.other_agents_rollout import OTHERS_STEP_BY_STEP_ROLLOUT_PARADIGMS
from rift.cbv.planning.forward_simulation.track_propagate.batch_kinematic_bicycle_model import BatchKinematicBicycleModel
from rift.cbv.planning.forward_simulation.track_propagate.batch_pid_controller import BatchPIDController
from rift.cbv.planning.forward_simulation.utils.kinematics_utils import compute_agents_vertices_torch, derive_kinematics
from rift.cbv.planning.forward_simulation.feature_builder.virtual_feature_builder import VirtualPlutoFeatureBuilder
from rift.cbv.planning.forward_simulation.utils.plot_utils import plot_virtual_step_scenario
from rift.cbv.planning.forward_simulation.utils.utils import tree_to_device, tree_map
from rift.cbv.planning.pluto.feature_builder.pluto_feature import PlutoFeature
from rift.util.torch_util import get_device_name


class StepTracker:
    name = "StepTracker"
    requires_model = True
    """
    This class implements a step-by-step tracking simulation paradigm.
    It is used to simulate the behavior of a vehicle that use the PID Controller 
    and the kinematic bicycle model for forward simulation given the specific trajectory.
    """

    def __init__(self, cfg):
        self.model = None
        self.device = get_device_name()
        self.chunk_size = cfg.chunk_size
        self.rollout_horizon = cfg.rollout_horizon  # number of time steps to simulate
        self.rollout_length = cfg.rollout_horizon + 1  # length of the rollout, including the current time step
        self.infer_interval = cfg.infer_interval  # interval of the model inference w.r.t. the rollout time step
        self.virtual_time_step = cfg.virtual_time_step  # time step of the virtual rollout simlation
        self.others_rollout_model = OTHERS_STEP_BY_STEP_ROLLOUT_PARADIGMS[cfg.others_rollout](
            rollout_length=self.rollout_length,
            infer_interval=self.infer_interval,
            virtual_time_step=self.virtual_time_step,
        )  # model for other agents rollout

        # rollout components
        self.batch_pid_controller = BatchPIDController()
        self.batch_kinematic_bicycle_model = BatchKinematicBicycleModel(self.virtual_time_step)
        
        self.virtual_feature_builder = VirtualPlutoFeatureBuilder()
        self.history_feature_builder = HistoryFeatureBuilder(self.virtual_feature_builder.history_samples, self.virtual_time_step)
    
    def set_model(self, model):
        """
        Set the model for the tracker.

        Parameters
        ----------
        model: torch.nn.Module
            The model to be used for inference.
        """
        self.model = copy.deepcopy(model).eval().to(self.device)

    def rollout(self, batch_data, batch_mask):
        """
        Simulate the step-by-step tracking of candidates trajectories.

        Parameters
        ----------
        batch_data: Padded batch data
            The input data for the tracking simulation.
        batch_mask: Dict[str, torch.Tensor]
            The mask for the batch data, indicating valid items.
        Returns
        -------
        batch rollout data
        """
        center_history_features = batch_data["center_hist_feats"]  # [B, Th, C1]
        trajectories = batch_data["traj"]                          # [B, R, M, T, 6]
        traj_valid_mask = batch_mask["traj"]                       # [B, R, M, T]

        B, R, M, T, _  = trajectories.shape
        _, Th, _ = center_history_features.shape
        G = R * M
        BG = B * G
        
        ref_trajectories = trajectories.reshape(BG, T, 6).contiguous()                          # [BG, T, 6]
        ref_traj_valid_mask = traj_valid_mask.reshape(B, G, T).contiguous()                     # [B, G, T]
        cur_rear_pos = center_history_features[:, -1, CIDX["rear_x"]:CIDX["rear_y"]+1]          # [B, 2]
        cur_rear_heading = center_history_features[:, -1, CIDX["rear_h"]]                       # [B]
        cur_rear_speed = center_history_features[:, -1, CIDX["rear_speed"]]                     # [B]
        center_shape = center_history_features[:, -1, CIDX["width"]:CIDX["length"] + 1]         # [B, 2]
        center_shape = center_shape.unsqueeze(1).expand(-1, G, -1)                              # [B, G, 2]

        rollout_center = [cur_rear_pos.repeat_interleave(G, dim=0)]                           # [BG, 2]
        rollout_heading = [cur_rear_heading.repeat_interleave(G, dim=0).unsqueeze(-1)]        # [BG, 1]
        rollout_speed = [cur_rear_speed.repeat_interleave(G, dim=0).unsqueeze(-1)]            # [BG, 1]

        # Initial forward
        next_pos_list, next_heading_list, next_speed_list = self._track_and_propagate(
            trajectories=ref_trajectories,       # [BG, T, 6] 
            global_pos=rollout_center[-1],       # [BG, 2]
            global_heading=rollout_heading[-1],  # [BG, 1]
            global_speed=rollout_speed[-1],      # [BG, 1]
        )
        # store the initial rollout info
        rollout_center.extend(next_pos_list)       # List[BG, 2]
        rollout_heading.extend(next_heading_list)  # List[BG, 1]
        rollout_speed.extend(next_speed_list)      # List[BG, 1]
        
        # update the center history features info
        center_history_features_deque = deque(
            center_history_features.repeat_interleave(G, dim=0).permute(1, 0, 2).contiguous(),  # [Th, BG, C1]
            maxlen=Th
        )  # [Th][BG, C1] the history features of the center vehicle
        
        for i in range(self.infer_interval):
            center_history_features_deque = self.history_feature_builder.update_center_history_features(
                rear_pos=next_pos_list[i],                              # [BG, 2]
                rear_heading=next_heading_list[i],                      # [BG, 1]
                rear_speed=next_speed_list[i],                          # [BG, 1]
                center_history_features=center_history_features_deque,  # [Th][BG, C1]
            )  # [Th][BG, C1]

        # update the others history features info
        others_history_features = batch_data["others_hist_feats"]    # [B, Th, N, C2]
        _, _, N, C2 = others_history_features.shape
        others_cur_pos = others_history_features[:, -1, :, OIDX["center_x"]:OIDX["center_y"] + 1]    # [B, N, 2]
        others_cur_heading = others_history_features[:, -1, :, OIDX["center_h"]:OIDX["center_h"]+1]  # [B, N, 1]
        others_cur_speed = others_history_features[:, -1, :, OIDX["center_vx"]:OIDX["center_vy"] + 1]              # [B, N, 2]
        others_shape = others_history_features[:, -1, :, OIDX["width"]:OIDX["length"] + 1]  # [B, N, 2]
        others_shape = others_shape.unsqueeze(1).expand(-1, G, -1, -1)                      # [B, G, N, 2]

        others_cur_states = torch.cat([
            others_cur_pos, others_cur_heading, others_cur_speed
        ], dim=-1)  # [B, N, 5] the current state of the other vehicles
        BG_others_cur_states = others_cur_states.unsqueeze(1).expand(-1, G, -1, -1).reshape(BG, N, 5)  # [BG, N, 5]

        BG_others_history_features = others_history_features.permute(1, 0, 2, 3)  # [Th, B, N, C2]
        BG_others_history_features = BG_others_history_features.unsqueeze(2).expand(-1, -1, G, -1, -1)  # [Th, B, G, N, C2]
        BG_others_history_features = BG_others_history_features.reshape(Th, BG, N, C2)  # [Th, BG, N, C2]
        others_history_features_deque = deque(
            BG_others_history_features,  # [Th][BG, N, C2]
            maxlen=Th
        )  # [Th][BG, N, C2] the history features of the other vehicles
        
        # init the others rollout state
        others_rollout = [BG_others_cur_states]

        # initialize the others rollout
        next_others_states = self.others_rollout_model.init_rollout(
            batch_data, batch_mask, G
        )  # List[[BG, N, 5]]
        
        others_rollout.extend(torch.unbind(next_others_states, dim=2))
        
        for i in range(self.infer_interval):
            others_history_features_deque = self.history_feature_builder.update_others_history_features(
                others_history_features=others_history_features_deque,     # [Th][BG, N, C2]
                virtual_state=next_others_states[:, :, i, :]               # [BG, N, 5] the virtual state of the other vehicles
            )  # [Th][BG, N, C2] the history features of the other vehicles

        # extract map and reference features data from the batch
        map_features = batch_data["map_feats"]           # Dict
        ref_features = batch_data["ref_feats"]           # Dict

        # start the step-by-step virtual forward
        step_count = self.rollout_horizon // self.infer_interval
        for step in range(1, step_count):  # step from 1 to horizon//infer time ratio, since we already have the first step
            rollout_center, rollout_heading, rollout_speed, others_rollout, \
                center_history_features_deque, others_history_features_deque = self._virtual_step(
                ref_trajectories=ref_trajectories,                             # [BG, T, 6]
                traj_valid_mask=ref_traj_valid_mask,                           # [B, G]
                rollout_center=rollout_center,                                 # List[[BG, 2]]
                rollout_heading=rollout_heading,                               # List[[BG, 1]]
                rollout_speed=rollout_speed,                                   # List[[BG, 1]]
                others_rollout=others_rollout,                                 # List[[BG, N, 5]]
                center_history_features_deque=center_history_features_deque,   # [Th][BG, C1]
                others_history_features_deque=others_history_features_deque,   # [Th][BG, N, C2]
                map_features=map_features,                                     # [B]
                ref_features=ref_features,                                     # [B] 
                step=step,
            )
        
        # delete the unnecessary variables to save memory
        del trajectories, traj_valid_mask,\
            ref_trajectories, ref_traj_valid_mask, map_features, ref_features, \
            center_history_features_deque, others_history_features_deque, BG_others_history_features, \
            center_history_features, others_history_features, BG_others_cur_states
        torch.cuda.empty_cache()

        # processing center agents rollout info
        rollout_center = torch.stack(rollout_center, dim=1).reshape(B, G, -1, 2)  # [B, G, Tr, 2]
        rollout_heading = torch.stack(rollout_heading, dim=1).reshape(B, G, -1)   # [B, G, Tr]
        rollout_speed = torch.stack(rollout_speed, dim=1).reshape(B, G, -1)       # [B, G, Tr]

        # approximate the acceleration through forward finite differences.
        rollout_speed, rollout_acc, rollout_angular_vel, rollout_angular_acc = derive_kinematics(
            headings=rollout_heading, speed=rollout_speed, time_step=self.virtual_time_step
        )

        center_vertices = compute_agents_vertices_torch(
            center=rollout_center,    # [B, G, Tr, 2]
            heading=rollout_heading,  # [B, G, Tr]
            shape=center_shape,       # [B, G, 2]
        )  # global coord, right-hand   [B, G, Tr, 4, 2]

        # process others rollout info
        others_rollout = torch.stack(others_rollout, dim=2).reshape(B, G, N, -1, 5)         # [B, G, N, Tr, 5]

        others_vertices = compute_agents_vertices_torch(
            center=others_rollout[..., :2],   # [B, G, N, Tr, 2]
            heading=others_rollout[..., 2],   # [B, G, N, Tr]
            shape=others_shape,               # [B, G, N, 2]
        )  # global coord, right-hand           [B, G, N, Tr, 4, 2]
        
        return {
            "center": rollout_center,                               # [B, G, Tr, 2]
            "heading": rollout_heading,                             # [B, G, Tr]
            "speed": rollout_speed,                                 # [B, G, Tr]
            "acceleration": rollout_acc,                            # [B, G, Tr] 
            "angular_velocity": rollout_angular_vel,                # [B, G, Tr]
            "angular_acceleration": rollout_angular_acc,            # [B, G, Tr]
            "center_vertices": center_vertices,                     # [B, G, Tr, 4, 2] 
            "others_vertices": others_vertices,                     # [B, G, N, Tr, 4, 2]
            "others_rollout": others_rollout                        # [B, G, N, Tr, 5]
        }
    
    def _virtual_step(self,
        ref_trajectories: torch.Tensor,                         # [BG, T, 6]
        traj_valid_mask: torch.Tensor,                          # [B, G, T]
        rollout_center: List[torch.Tensor],                     # List[[BG, 2]]
        rollout_heading: List[torch.Tensor],                    # List[[BG, 1]]
        rollout_speed: List[torch.Tensor],                      # List[[BG, 1]]
        others_rollout: List[torch.Tensor],                     # List[[BG, N, 5]]
        center_history_features_deque: Deque[torch.Tensor],     # [Th][BG, C1] the center vehicle feature to build pluto feature
        others_history_features_deque: Deque[torch.Tensor],     # [Th][BG, N, C2] the other vehicles feature to build pluto feature
        map_features: Dict[str, torch.Tensor],                  # Dict of padded tensor
        ref_features: Dict[str, torch.Tensor],                  # Dict of padded tensor 
        step: int,
    ):
        # 1. build the virtual feature
        virtual_features_infos = self._build_virtual_features_infos(
            center_history_features=center_history_features_deque,
            others_history_features=others_history_features_deque,
            traj_valid_mask=traj_valid_mask,
            map_features=map_features,
            ref_features=ref_features,
        )
        
        # 2. parallel model inference to get the center rollout traj and others rollout pred
        center_rollout_traj, others_rollout_pred = self.model_forward(
            virtual_features_infos,
            ref_trajectories,
            rollout_center,
            rollout_heading,
            step=step
        )  # [BG, T, 6]

        # 3. track and propagate the best center trajectories
        cur_index = step * self.infer_interval
        next_pos_list, next_heading_list, next_speed_list = self._track_and_propagate(
            trajectories=center_rollout_traj,           # [BG, T, 6]
            global_pos=rollout_center[cur_index],       # [BG, 2]
            global_heading=rollout_heading[cur_index],  # [BG, 1]
            global_speed=rollout_speed[cur_index],       # [BG, 1]
        )

        # 4. update the others rollout state
        others_rollout = self.others_rollout_model.update_step_rollout(
            others_rollout=others_rollout,               # List[[BG, N, 5]]
            others_rollout_pred=others_rollout_pred,     # [BG, N, T_ratio, 5]
            center_global_pos=rollout_center[cur_index],        # [BG, 2]
            center_global_heading=rollout_heading[cur_index],   # [BG, 1]
        )

        # 5. save the next state to the rollout
        rollout_center.extend(next_pos_list)       # [BG, 2]
        rollout_heading.extend(next_heading_list)  # [BG, 1]
        rollout_speed.extend(next_speed_list)      # [BG, 1]
        for i in range(1, self.infer_interval + 1):
            # 6. update the center history feature for next step
            propogate_index = step * self.infer_interval + i
            center_history_features_deque = self.history_feature_builder.update_center_history_features(
                rear_pos=rollout_center[propogate_index],               # [BG, 2]
                rear_heading=rollout_heading[propogate_index],          # [BG, 1]
                rear_speed=rollout_speed[propogate_index],              # [BG, 1]
                center_history_features=center_history_features_deque,  # [Th][BG, C1]
            )
            # 7. update the others history features for next step
            others_history_features_deque = self.history_feature_builder.update_others_history_features(
                others_history_features=others_history_features_deque,  # [Th][BG, N, C2]
                virtual_state=others_rollout[propogate_index],          # [BG, N, 5]
            )
        return rollout_center, rollout_heading, rollout_speed, others_rollout, center_history_features_deque, others_history_features_deque

    def _build_virtual_features_infos(self,
        center_history_features: Deque[torch.Tensor],  # [Th][BG, C1]
        others_history_features: Deque[torch.Tensor],  # [Th][BG, N, C2]
        traj_valid_mask: torch.Tensor,                 # [B, G, T]
        map_features: Dict[str, torch.Tensor],         # Dict of padded tensor
        ref_features: Dict[str, torch.Tensor],         # Dict of padded tensor
    ) -> List[PlutoFeature]:
        """
        Build the virtual feature infos for the current rollout state.

        Parameters
        ----------
        center_history_features:
            The rollout history features of the center vehicle.
        others_history_features:
            The rollout history states of the other vehicles.
        traj_valid_mask: torch.Tensor:
            The mask for the valid trajectories, shape [BG,].
        map_features: Dict:
            The map features to be used for inference.
        ref_features: Dict:
            The reference line features to be used for inference.
        Returns
        -------
        virtual_features_infos: Dict
        """
        # reshape the history features
        BG_center_features = torch.stack(list(center_history_features), dim=1)  # [BG, Th, C1]
        BG_others_features = torch.stack(list(others_history_features), dim=2)  # [BG, N, Th, C2]
        B, G, T = traj_valid_mask.shape
        BG, N, Th, _ = BG_others_features.shape
        
        BG_valid_index = traj_valid_mask.any(dim=-1).reshape(BG)  # [BG] whether the trajectory is valid
        BG_valid_index = BG_valid_index.nonzero(as_tuple=False).squeeze(1)

        virtual_features_infos = {
            "BG_center_features": BG_center_features,      # [BG, Th, C1]
            "BG_others_features": BG_others_features,      # [BG, N, Th, C2]
            "map_features": map_features,                  # Dict of padded tensor
            "ref_features": ref_features,                  # Dict of padded tensor
            "BG_valid_index": BG_valid_index,              # [BG] the valid index of the virtual features
            "group_num": G,
            "others_num": N,
            "batch_group": BG,
        }

        return virtual_features_infos

    def _track_and_propagate(self,
        trajectories: torch.Tensor,      # [BG, T, 6]
        global_pos: torch.Tensor,        # [BG, 2]
        global_heading: torch.Tensor,    # [BG, 1]
        global_speed: torch.Tensor,      # [BG, 1]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply one step tracking and propagating

        Parameters
        ----------
        trajectories:
            Candidates trajectories to be simulated.
        global_pos:
            The global position of the vehicle
        global_heading:
            The global heading of the vehicle
        global_speed:
            The speed of the vehicle

        Returns
        -------
        next_pos: torch.Tensor [BG, 2]
        next_heading: torch.Tensor [BG, 1]
        next_speed: torch.Tensor [BG, 1]
        """
        heading = torch.atan2(trajectories[..., 3], trajectories[..., 2])   # [BG, T]
        out_trajectories = torch.cat([trajectories[..., :2], heading.unsqueeze(-1)], dim=-1)  # shape: [BG, T, 3]
        
        # trajectory start from the center of the vehicle (local coordinate) .clone() is necessary to avoid in-place operation
        first_pts = out_trajectories[:, 0, :2].clone()  # [BG, 2]
        local_traj_pos = out_trajectories[:, :, :2] - first_pts.unsqueeze(1) # broadcast subtract [BG, T, 2]

        # compute the PID control actions (throttle, steer, brake)
        actions = self.batch_pid_controller.control_pid(local_pos=local_traj_pos, speed=global_speed.squeeze(1))  # [BG, 3] throttle, steer, brake
        # compute the kinematic model
        next_pos_list, next_headings_list, next_speeds_list = [], [], []
        cur_pos = global_pos                     # [BG, 2]
        cur_heading = global_heading.squeeze(1)  # [BG,]
        cur_speed = global_speed.squeeze(1)      # [BG,]

        for i in range(self.infer_interval):
            next_pos, next_headings, next_speeds = self.batch_kinematic_bicycle_model.forward(
                locations=cur_pos,            # [BG, 2]
                headings=cur_heading,         # [BG,]
                speeds=cur_speed,             # [BG,]
                actions=actions               # [BG, 3] throttle, steer, brake
            )
            cur_pos = next_pos  # update the cur position for the next step
            cur_heading = next_headings  # update the cur heading for the next step
            cur_speed = next_speeds  # update the cur speed for the next step

            next_pos_list.append(next_pos)                         # [BG, 2]
            next_headings_list.append(next_headings.unsqueeze(1))  # [BG, 1]
            next_speeds_list.append(next_speeds.unsqueeze(1))      # [BG, 1]

        return next_pos_list, next_headings_list, next_speeds_list

    def model_forward(self,
        virtual_features_infos,      # Dict
        ref_trajectories,            # [BG, T, 6]
        rollout_center,              # List[(BG, 2)]
        rollout_heading,             # List[(BG, 1)]
        step,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward the model with the virtual feature.

        Parameters
        ----------
        virtual_features_infos: Dict
            The virtual features to be used for building virtual features
        ref_trajectories: torch.Tensor
            The original candidate trajectories, shape [BG, T, 6].
        rollout_center: List[torch.Tensor]
            The rollout center positions at each step, used for inference.
        rollout_heading: List[torch.Tensor]
            The rollout heading angles at each step, used for inference.
        step: int
            The current step of the rollout, used for logging and debugging.

        Returns
        -------
        torch.Tensor
            The center rollout trajectory [BG, T, 6]
            The others rollout prediction [BG, N, T_ratio+1, 5]
        """
        BG_valid_index = virtual_features_infos["BG_valid_index"]  # [K]
        K = BG_valid_index.shape[0]  # number of valid features
        BG = virtual_features_infos["batch_group"]  # B * G
        G = virtual_features_infos["group_num"]  # number of groups (R * M)
        N = virtual_features_infos["others_num"]  # number of others vehicles (N)
        main_dtype, main_device = ref_trajectories.dtype, ref_trajectories.device

        # prepare the center rollout trajectory [BG, T, 6]
        center_rollout_traj = torch.empty_like(ref_trajectories)
        # prepare the others rollout prediction [BG, N, T_ratio+1, 5]
        others_rollout_pred = torch.empty(BG, N, self.infer_interval, 5, dtype=main_dtype, device=main_device)

        @torch.inference_mode()
        def _model_infer_chunk(chunk_id: int) -> Tuple[int, torch.Tensor, torch.Tensor]:
            chunk_device = self.device

            start, end = chunk_id * self.chunk_size, min((chunk_id + 1) * self.chunk_size, K)
            BG_idx_chunk = BG_valid_index[start:end]  # [chunk_size] indices of the current chunk
            B_idx_chunk = BG_idx_chunk // G           # [chunk_size] batch indices
            # extract specific B data
            BG_center_features = virtual_features_infos["BG_center_features"][BG_idx_chunk].to(chunk_device)  # [chunk_size, Th, C1]
            BG_others_features = virtual_features_infos["BG_others_features"][BG_idx_chunk].to(chunk_device)  # [chunk_size, N, Th, C2]
            # extract the map and ref features for the current chunk
            map_features = tree_map(
                lambda x: x[B_idx_chunk], virtual_features_infos["map_features"]
            )  # Dict of padded tensor, [chunk_size]
            map_features = tree_to_device(map_features, chunk_device)  # move to the current chunk device
            ref_features = tree_map(
                lambda x: x[B_idx_chunk], virtual_features_infos["ref_features"]
            )  # Dict of padded tensor, [chunk_size]
            ref_features = tree_to_device(ref_features, chunk_device)  # move to the current chunk device
            # Pluto Data
            chunk_pluto_data = self.virtual_feature_builder.build_feature(
                BG_center_features=BG_center_features,      # [chunk_size, Th, C1]
                BG_other_features=BG_others_features,       # [chunk_size, N, Th, C2]
                map_features=map_features,                  # [chunk_size] chunked map features
                ref_features=ref_features,                  # [chunk_size] chunked ref features
            )
            # forward inference
            pluto_output = self.model(chunk_pluto_data)

            # fill the others rollout prediction [chunk_size, N, T_ratio, 5]
            others_rollout_pred[BG_idx_chunk] = pluto_output["output_prediction"][:, :, :self.infer_interval, :].to(main_device)
            # fill the center rollout trajectory [chunk_size, T, 6]
            center_rollout_traj[BG_idx_chunk] = self._find_rollout_trajectories(
                pluto_output=pluto_output,
                pluto_data=chunk_pluto_data,
            ).to(main_device)  # [chunk_size, T, 6]

            # plot virtual step scenario
            # plot_virtual_step_scenario(chunk_pluto_data, pluto_output, self.infer_interval, step)

        # Calculate total chunks based on chunk size
        total_chunks  = math.ceil(K / self.chunk_size)

        for cid in range(total_chunks):
            _model_infer_chunk(cid)

        return center_rollout_traj, others_rollout_pred  # [BG, T, 6], [BG, N, T_ratio+1, 5]

    def _find_rollout_trajectories(self,
        pluto_output: Dict[str, torch.Tensor],
        pluto_data: Dict[str, torch.Tensor],
    ) -> torch.Tensor:        # -> [BG, T, 6]
        """
        Inference the model and pick the trajectory whose logit is the largest.

        Parameters
        ----------
        pluto_output: Dict[str, torch.Tensor]
            The output of the model, containing the virtual probability and other information.
        pluto_data: Dict[str, torch.Tensor]
            The input data for the model, containing the virtual features.

        Returns
        -------
        torch.Tensor
            The best-scoring trajectory.
        """
        virtual_trajectories = pluto_output["trajectory"]  # [BG, R, M, T, 6]
        virtual_probability = pluto_output["probability"]  # [BG, R, M]

        # mask the invalid trajectories probability
        ref_padding_mask = ~pluto_data["reference_line"]["valid_mask"].any(-1)  # [BG, R]
        virtual_probability.masked_fill_(ref_padding_mask.unsqueeze(-1), -1e8)  # [BG, R, M]

        BG, R, M, _, _ = virtual_trajectories.shape
        virtual_probs_flat = virtual_probability.view(BG, R * M)     # [BG, R*M]

        best_flat_idx = virtual_probs_flat.argmax(dim=1)             # [BG]
        r_idx = best_flat_idx // M       # integer division → R index  [BG]
        m_idx = best_flat_idx %  M       # modulo → M index            [BG]

        # build batch & group indices for advanced indexing
        row_idx = torch.arange(BG, device=virtual_trajectories.device)       # [BG]
        # Find the trajectory with the highest score
        rollout_trajectories  = virtual_trajectories[row_idx, r_idx, m_idx]  # [BG, T, 6]

        # Ensure contiguous memory layout for possible downstream ops
        return rollout_trajectories.contiguous()  # [BG, T, 6]
    

if __name__ == "__main__":
    import torch
    import os
    import glob
    import time
    import pickle
    from rift.cbv.planning.pluto.model.pluto_model import PlanningModel
    from rift.cbv.planning.forward_simulation.utils.plot_utils import ForwardSimPlotter
    from rift.cbv.planning.forward_simulation.utils.utils import collate_advantage_info
    from omegaconf import OmegaConf, DictConfig

    # Set device
    if not torch.cuda.is_available():
        os.environ["MODEL_DEVICE"] = 'cpu'
        DEVICE = 'cpu'
    else:
        os.environ["MODEL_DEVICE"] = 'cuda'
        DEVICE = 'cuda'

    MODEL_DIR = 'rift/cbv/planning/model_ckpt/rift_pluto/rift_plus.ckpt'
    DATA_DIR = 'rift/cbv/planning/forward_simulation/traj_eval/test/data/'
    PLOT_BATCH_IDX = 0  # Index of the batch to plot

    cfg: DictConfig = OmegaConf.create({
        "rollout_horizon": 40,
        "chunk_size": 256,
        "virtual_time_step": 0.1,
        "infer_interval": 5,
        "others_rollout": "pred"
    })

    batch_center_history_features = []
    batch_trajectories = []
    batch_probabilities = []
    batch_predictions = []
    batch_ref_line_pos = []
    batch_ref_line_angle = []
    batch_others_history_features = []
    batch_others_cur_actions = []
    batch_map_features = []
    batch_map_polygons = []
    batch_ref_features = []

    # Path to the data file
    filename_list = glob.glob(os.path.join(DATA_DIR, 'simdata_Town03*.pkl'))
    load_time_start = time.time()
    for file_path in filename_list:
        # Load the data
        with open(file_path, 'rb') as f:
            sim_data = pickle.load(f)
        
        batch_center_history_features.append(sim_data['center_history_features'])  # List[torch.Tensor]
        batch_trajectories.append(sim_data['trajectories'])  # List[torch.Tensor]
        batch_probabilities.append(sim_data['probabilities'])  # List[torch.Tensor]
        batch_predictions.append(sim_data['predictions'])  # List[torch.Tensor]
        batch_ref_line_pos.append(sim_data['ref_line_pos'])  # List[List[torch.Tensor]]
        batch_ref_line_angle.append(sim_data['ref_line_angle'])  # List[List[torch.Tensor]]
        batch_others_history_features.append(sim_data['others_history_features'])  # List[List[torch.Tensor]]
        batch_others_cur_actions.append(sim_data['others_cur_actions'])  # List[torch.Tensor]
        batch_map_features.append(sim_data['map_features'])  # List[Dict]
        batch_map_polygons.append(sim_data['map_polygons'])  # List[Dict]
        batch_ref_features.append(sim_data['ref_features'])  # List[Dict]
    load_time_end = time.time()
    print(f"[INFO] Load batches of data, time:{load_time_end - load_time_start:.2f} seconds")
    
    collate_time_start = time.time()
    batch_data, batch_mask = collate_advantage_info(
        batch_center_history_features,
        batch_trajectories,
        batch_probabilities,
        batch_predictions,
        batch_ref_line_pos,
        batch_ref_line_angle,
        batch_others_history_features,
        batch_others_cur_actions,
        batch_map_features,
        batch_map_polygons,
        batch_ref_features,
    )
    collate_time_end = time.time()
    print(f"[INFO] Collate batches of data, time:{collate_time_end - collate_time_start:.2f} seconds")

    # Load the model
    pluto_model = PlanningModel(radius=120)
    ckpt = torch.load(MODEL_DIR, map_location=DEVICE)
    state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items()}
    pluto_model.load_state_dict(state_dict, strict=True)  # Load the model state dict
    pluto_model = pluto_model.to(DEVICE)  # Move the model to the correct device

    # Instantiate the forward_simulator
    forward_simulator = StepTracker(cfg)
    forward_simulator.set_model(pluto_model)  # Set the model for the tracker

    forward_time_start = time.time()
    batch_rollout = forward_simulator.rollout(batch_data, batch_mask)
    forward_time_end = time.time()
    print(f"[INFO] Forward simulation finished, time:{forward_time_end - forward_time_start:.2f} seconds")

    SimPlotter = ForwardSimPlotter()
    SimPlotter.plot_forward_simulation_results(
        batch_data=batch_data,
        batch_rollout=batch_rollout,
        batch_mask=batch_mask,
        tracker_name=forward_simulator.name,
        plot_batch_idx=PLOT_BATCH_IDX
    )


