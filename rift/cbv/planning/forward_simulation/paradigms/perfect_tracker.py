#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : perfect_tracker.py
@Date    : 2025/05/24
'''

import torch
from rift.cbv.planning.forward_simulation.feature_builder.history_feature_builder import CIDX
from rift.cbv.planning.forward_simulation.other_agents_rollout import OTHERS_CONSTANT_ROLLOUT_PARADIGMS
from rift.cbv.planning.forward_simulation.track_propagate.batch_kinematic_bicycle_model import BatchKinematicBicycleModel
from rift.cbv.planning.forward_simulation.track_propagate.batch_pid_controller import BatchPIDController
from rift.cbv.planning.forward_simulation.utils.kinematics_utils import compute_agents_vertices_torch, derive_kinematics


class PerfectTracker:
    name = "PerfectTracker"
    requires_model = False
    """
    This class implements a perfect tracking simulation paradigm.
    It is used to simulate the behavior of a vehicle that perfectly follow a given trajectory.
    """

    def __init__(self, cfg):
        self.rollout_length = cfg.rollout_horizon + 1  # length of the rollout, including the current time step
        self.infer_interval = cfg.infer_interval  # the ratio of inference time to real time
        self.virtual_time_step = cfg.virtual_time_step  # time step of the virtual rollout simlation
        # rollout components
        self.batch_pid_controller = BatchPIDController()
        self.batch_kinematic_bicycle_model = BatchKinematicBicycleModel(self.virtual_time_step)

        # model for other agents rollout (constant paradigm)
        self.others_rollout_model = OTHERS_CONSTANT_ROLLOUT_PARADIGMS[cfg.others_rollout](
            rollout_length=self.rollout_length,
            infer_interval=self.infer_interval,
            virtual_time_step=self.virtual_time_step,
        )

    def rollout(self, batch_data, batch_mask):
        """
        Forward simulation of the tracking paradigm.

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
        # others agents rollout
        batch_others_rollout = self.others_rollout_model.batch_others_rollout(batch_data, batch_mask)
        # center vehicle rollout
        batch_rollout = self.batch_center_rollout(batch_data, batch_mask, batch_others_rollout)
        # update other rollout vertices

        return batch_rollout

    def batch_center_rollout(self, batch_data, batch_mask, batch_others_rollout):
        """
        Simulate the perfect tracking of a batch of trajectories that the vehicle will follow the trajectory exactly.

        Parameters
        ----------
        batch_data: Padded batch data
            The input data for the tracking simulation.
        batch_mask: Dict[str, torch.Tensor]
            The mask for the batch data, indicating valid items.
        batch_others_rollout: Dict[str, torch.Tensor]
            The rollout data of other agents.

        Returns
        -------
        batch rollout data
        """
        center_history_features = batch_data["center_hist_feats"]  # [B, Th, C1]
        trajectories = batch_data["traj"]                          # [B, R, M, T, 6]

        B, R, M, T, _ = trajectories.shape
        G = R * M
        BG = B * G

        heading = torch.atan2(trajectories[..., 3], trajectories[..., 2])             # [B, R, M, T]
        out_traj = torch.cat([trajectories[..., :2], heading.unsqueeze(-1)], dim=-1)  # [B, R, M, T, 3]
        # flatten R, M
        out_traj = out_traj.reshape(B, G, T, 3).contiguous()                          # [B, G, T, 3]

        # local trajectory start from the center of the vehicle (.clone() to avoid in-place operation)
        first_pts = out_traj[:, :, 0, :2].clone()                                     # [B, G, 2]
        out_traj[:, :, :, :2] -= first_pts.unsqueeze(2)

        # <------------ local to global start ----------->
        cur_rear_pos = center_history_features[:, -1, CIDX["rear_x"]:CIDX["rear_y"]+1]  # [B, 2]
        cur_rear_heading = center_history_features[:, -1, CIDX["rear_h"]]           # [B]
        cos_h = torch.cos(cur_rear_heading)                        # (B,)
        sin_h = torch.sin(cur_rear_heading)
        rot_mat = torch.stack((
            torch.stack([ cos_h,  sin_h], dim=-1),
            torch.stack([-sin_h,  cos_h], dim=-1)
            ), dim=-2
        )  # [B, 2, 2]
        ref_traj_pos = torch.einsum('bgti,bij->bgtj', out_traj[..., :2], rot_mat) + cur_rear_pos[:, None, None, :]  # [B, G, T, 2]
        ref_traj_heading  = out_traj[...,  2] + cur_rear_heading[:, None, None]              # [B, G, T]
        # <------------ local to global end ------------->

        # rollout trajectory (only the first self.rollout_length steps)
        rollout_center = ref_traj_pos[:, :, :self.rollout_length]           # [B, G, Tr, 2]  view
        rollout_heading  = ref_traj_heading[:, :, :self.rollout_length]     # [B, G, Tr]     view
        others_rollout = batch_others_rollout["others_rollout"]                   # [B, G, N, Tr, 5]
        others_vertices = batch_others_rollout["others_vertices"]                 # [B, G, N, Tr, 4, 2]
        
        # approximate the speed and acceleration through forward finite differences.
        rollout_speed, rollout_acc, rollout_angular_vel, rollout_angular_acc = derive_kinematics(
            headings=rollout_heading, positions=rollout_center, time_step=self.virtual_time_step
        )

        # vehicle shape
        center_shape = center_history_features[:, -1, CIDX["width"]:CIDX["length"] + 1]  # [B, 2]
        center_shape = center_shape.unsqueeze(1).expand(-1, G, -1)              # [B, G, 2]

        center_vertices = compute_agents_vertices_torch(
            center=rollout_center,     # [B, G, Tr, 2]
            heading=rollout_heading,   # [B, G, Tr]
            shape=center_shape,        # [B, G, 2]
        ) # global coord, right-hand   # [B, G, Tr, 4, 2]

        return {
            "center": rollout_center,                       # [B, G, Tr, 2]
            "heading": rollout_heading,                     # [B, G, Tr]
            "speed": rollout_speed,                         # [B, G, Tr]
            "acceleration": rollout_acc,                    # [B, G, Tr] 
            "angular_velocity": rollout_angular_vel,        # [B, G, Tr]
            "angular_acceleration": rollout_angular_acc,    # [B, G, Tr]
            "center_vertices": center_vertices,             # [B, G, Tr, 4, 2] 
            "others_vertices": others_vertices,             # [B, G, N, Tr, 4, 2]
            "others_rollout": others_rollout                # [B, G, N, Tr, 5]
        }
    

if __name__ == "__main__":
    import torch
    import glob
    import os
    import time
    import pickle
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

    DATA_DIR = 'rift/cbv/planning/forward_simulation/traj_eval/test/data/'
    PLOT_BATCH_IDX = 0  # Index of the batch to plot

    cfg: DictConfig = OmegaConf.create({
        "rollout_horizon": 40,
        "infer_interval": 5,
        "chunk_size": 128,
        "virtual_time_step": 0.1,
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

    # Instantiate the tracker
    forward_simulator = PerfectTracker(cfg)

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
