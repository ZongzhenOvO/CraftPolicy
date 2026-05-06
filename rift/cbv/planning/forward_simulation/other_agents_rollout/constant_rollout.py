#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : constant_rollout.py
@Date    : 2025/07/07
'''



from typing import List

import torch

from rift.cbv.planning.forward_simulation.feature_builder.history_feature_builder import CIDX, OIDX
from rift.cbv.planning.forward_simulation.other_agents_rollout.utils import convert_to_global_coordinates
from rift.cbv.planning.forward_simulation.track_propagate.batch_kinematic_bicycle_model import BatchKinematicBicycleModel
from rift.cbv.planning.forward_simulation.utils.kinematics_utils import compute_agents_vertices_torch


class ConstantPredictRollout:
    name = "ConstantPredictRollout"
    """
    This class is responsible for predicting the future states of agents based on
    their initial current states in the virtual domain.
    """
    def __init__(self, rollout_length: int, infer_interval: int, virtual_time_step: float):
        self.rollout_length = rollout_length
        self.T_ratio = infer_interval
        self.virtual_time_step = virtual_time_step
        # for step by step mode
        self.step_index = 0
        self.others_pred_rollout = None
        self.others_pred_vertices = None
        # for propogation paradigm
        self.batch_kinematic_bicycle_model = BatchKinematicBicycleModel(self.virtual_time_step)

    def init_rollout(self, batch_data, batch_mask, group_num):
        """
        Initialize the rollout for the other agents based on their history states and actions.

        Parameters
        ----------
        batch_data: Padded batch data
            The input data for the tracking simulation.
        batch_mask: Dict[str, torch.Tensor]
            The mask for the batch data, indicating valid items.
        group_num: int
            The number of groups in the batch data.

        Returns
        -------
        None
        """
        others_pred_rollout_dict = self.batch_others_rollout(batch_data, batch_mask)
        others_pred_rollout = others_pred_rollout_dict["others_rollout"]  # [B, G, N, Tr, 5]
        others_pred_vertices = others_pred_rollout_dict["others_vertices"]  # [B, G, N, Tr, 4, 2]
        # reshape
        B, G, N, Tr, _ = others_pred_rollout.shape
        self.others_pred_rollout = others_pred_rollout.reshape(B * G, N, Tr, 5)  # [BG, N, Tr, 5]
        self.others_pred_vertices = others_pred_vertices.reshape(B * G, N, Tr, 4, 2)  # [BG, N, Tr, 4, 2]

        # remove the first step and take T ratio step
        next_others_states = self.others_pred_rollout[:, :, self.step_index:self.T_ratio + self.step_index, :]  # [BG, N, T_ratio, 5]
        self.step_index += self.T_ratio  # update the step index for the next rollout

        return next_others_states
    

    def update_step_rollout(self,
        others_rollout: List[torch.Tensor],  # List[[BG, N, 5]]
        others_rollout_pred: torch.Tensor,  # [BG, N, T_ratio + 1, 5]
        center_global_pos: torch.Tensor,  # [BG, 2]
        center_global_heading: torch.Tensor,  # [BG, 1]
    ):
        """
        Update the rollout for the other agents based on the predicted trajectories.

        Parameters
        ----------
        others_rollout: List[torch.Tensor]
            The current rollout states of the other agents.
        others_rollout_pred: torch.Tensor
            The predicted trajectories of the other agents.

        Returns
        -------
        List[torch.Tensor]
            The updated rollout states of the other agents.
        """
        # take T ratio step
        global_others_pred = self.others_pred_rollout[:, :, self.step_index:self.T_ratio + self.step_index, :]  # [BG, N, T_ratio, 5]
        self.step_index += self.T_ratio  # update the step index for the next rollout

        others_rollout.extend(torch.unbind(global_others_pred, dim=2))

        return others_rollout
        

    def batch_others_rollout(self, batch_data, batch_mask) -> List[torch.Tensor]:
        """
        Rollout the other agents based on their history states and actions.

        Parameters
        ----------
        batch_data: Padded batch data
            The input data for the tracking simulation.
        batch_mask: Dict[str, torch.Tensor]
            The mask for the batch data, indicating valid items.

        Returns
        -------
        batch other rollout data
        """
        predictions = batch_data["others_pred"]  # [B, N, T, 5]  (5: center_x, center_y, heading, vx, vy)
        others_cur_feats = batch_data["others_hist_feats"][:, -1, :, :]                 # [B, N, C2]
        others_shape = others_cur_feats[:, :, OIDX["width"]:OIDX["length"] + 1]         # [B, N, 2]

        center_history_features = batch_data["center_hist_feats"]  # [B, Th, C1]
        cur_rear_pos = center_history_features[:, -1, CIDX["rear_x"]:CIDX["rear_y"]+1]    # [B, 2]
        cur_rear_heading = center_history_features[:, -1, CIDX["rear_h"]]                 # [B]

        _, R, M, _, _ = batch_data["traj"].shape    # [B, R, M, T, 6]
        G = R * M
        
        # for coordinate transformation
        origin = cur_rear_pos.unsqueeze(1).unsqueeze(2) # [B, 1, 1, 2]
        angle = cur_rear_heading.unsqueeze(1).unsqueeze(2).unsqueeze(3)  # [B, 1, 1, 1]

        batch_others_rollout = predictions[:, :, :self.rollout_length, :]  # [B, N, Tr, 5]

        # convert the local coordinates to global coordinates
        batch_others_rollout = convert_to_global_coordinates(
            others_rollout_pred=batch_others_rollout,  # [B, N, Tr, 5]
            origin=origin,  # [B, 1, 1, 2]
            angle=angle,  # [B, 1, 1, 1]
        )  # [B, N, Tr, 5]

        # compute the vertices of the oriented bounding boxes
        verts_bn = compute_agents_vertices_torch(
            center=batch_others_rollout[..., :2],      # [B, N, Tr, 2]
            heading=batch_others_rollout[..., 2],      # [B, N, Tr]
            shape=others_shape                         # [B, N, 2]
        )  # [B, N, Tr, 4, 2]

        others_rollout = batch_others_rollout.unsqueeze(1).expand(-1, G, -1, -1, -1)  # [B, G, N, Tr, 5]
        others_vertices = verts_bn.unsqueeze(1).expand(-1, G, -1, -1, -1, -1)  # [B, G, N, Tr, 4, 2]

        return {
            "others_rollout": others_rollout,     # [B, G, N, Tr, 5]
            "others_vertices": others_vertices    # [B, G, N, Tr, 4, 2]
        }


class ConstantPropagateRollout(ConstantPredictRollout):
    name = "ConstantPropagateRollout"
    """
    This class is responsible for predicting the future states of agents based on 
    their current states and actions in the virtual domain using the rule-based propogation.
    """
    def __init__(self, rollout_length: int, infer_interval: int, virtual_time_step: float):
        super().__init__(rollout_length, infer_interval, virtual_time_step)

    def batch_others_rollout(self, batch_data, batch_mask)-> List[torch.Tensor]:
        """
        Rollout the other agents based on their history states and actions.

        Parameters
        ----------
        batch_data: Padded batch data
            The input data for the tracking simulation.
        batch_mask: Dict[str, torch.Tensor]
            The mask for the batch data, indicating valid items.

        Returns
        -------
        batch other rollout data
        """
        # unpack and shape info
        hist_feats = batch_data["others_hist_feats"]                               # [B, Th, N, C2]
        actions = batch_data["others_act"]                                         # [B, N, 3]
        others_shape = hist_feats[:, -1, :, OIDX["width"]:OIDX["length"] + 1]      # [B, N, 2]
        # extract tensor shape info
        B, Th, N, _ = hist_feats.shape
        _, R, M, _, _ = batch_data["traj"].shape                                   # [B, R, M, T, 6]
        G = R * M
        device, dtype = hist_feats.device, hist_feats.dtype

        # extract the current features
        last_frame = hist_feats[:, -1]                                        # [B, N, C2]
        cur_loc = last_frame[..., OIDX["center_x"]:OIDX["center_y"] + 1]      # [B, N, 2]
        cur_hdg = last_frame[..., OIDX["center_h"]]                           # [B, N]
        cur_spd = last_frame[..., OIDX["center_speed"]]                       # [B, N]

        # pre-allocate the future rollout for the center vehicle
        batch_others_rollout = torch.empty((B, N, self.rollout_length, 5), device=device, dtype=dtype)  # [B, N, Tr, 5]

        # init t = 0
        batch_others_rollout[..., 0, 0:2] = cur_loc
        batch_others_rollout[..., 0, 2]   = cur_hdg
        batch_others_rollout[..., 0, 3]   = cur_spd * torch.cos(cur_hdg)
        batch_others_rollout[..., 0, 4]   = cur_spd * torch.sin(cur_hdg)

        # flatten [B, N to [B*N]
        loc  = cur_loc.reshape(-1, 2)        # [B*N, 2]
        hdg  = cur_hdg.reshape(-1)           # [B*N]
        spd  = cur_spd.reshape(-1)           # [B*N]
        act  = actions.reshape(-1, 3)        # [B*N, 3]

        # compute the batch_other_rollout
        for t in range(1, self.rollout_length):
            # forecast future states
            loc, hdg, spd = self.batch_kinematic_bicycle_model.forecast_other_vehicles(
                loc, hdg, spd, act
            )
            # back to [B, N] shape
            loc_b  = loc.view(B, N, 2)
            hdg_b  = hdg.view(B, N)
            spd_b  = spd.view(B, N)

            # write into the rollout tensor
            batch_others_rollout[..., t, 0:2] = loc_b
            batch_others_rollout[..., t, 2]   = hdg_b
            batch_others_rollout[..., t, 3]   = spd_b * torch.cos(hdg_b)
            batch_others_rollout[..., t, 4]   = spd_b * torch.sin(hdg_b)

        # compute the vertices of the oriented bounding boxes
        verts_bn = compute_agents_vertices_torch(
            center=batch_others_rollout[..., :2],    # [B, N, Tr, 2]
            heading=batch_others_rollout[..., 2],    # [B, N, Tr]
            shape=others_shape                       # [B, N, 2]
        )  # [B, N, Tr, 4, 2]

        others_rollout = batch_others_rollout.unsqueeze(1).expand(-1, G, -1, -1, -1)  # [B, G, N, Tr, 5]
        others_vertices = verts_bn.unsqueeze(1).expand(-1, G, -1, -1, -1, -1)  # [B, G, N, Tr, 4, 2]

        return {
            "others_rollout": others_rollout,     # [B, G, N, Tr, 5]
            "others_vertices": others_vertices    # [B, G, N, Tr, 4, 2]
        }



