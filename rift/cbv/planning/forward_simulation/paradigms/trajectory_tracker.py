#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : trajectory_tracker.py
@Date    : 2025/05/24
'''
import torch

from rift.cbv.planning.forward_simulation.feature_builder.history_feature_builder import CIDX
from rift.cbv.planning.forward_simulation.paradigms.perfect_tracker import PerfectTracker
from rift.cbv.planning.forward_simulation.utils.kinematics_utils import compute_agents_vertices_torch, derive_kinematics


class TrajectoryTracker(PerfectTracker):
    name = "TrajectoryTracker"
    requires_model = False
    """
    This class implements a trajectory tracking simulation paradigm.
    It is used to simulate the behavior of a vehicle that use the PID Controller 
    and the kinematic bicycle model for forward simulation given the specific trajectory.
    """

    def __init__(self, cfg):
        super().__init__(cfg=cfg)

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
        device = trajectories.device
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
        cur_rear_heading = center_history_features[:, -1, CIDX["rear_h"]]               # [B]
        cur_rear_speed = center_history_features[:, -1, CIDX["rear_speed"]]             # [B]
        cos_h = torch.cos(cur_rear_heading)  # [B,]
        sin_h = torch.sin(cur_rear_heading)
        rot_mat = torch.stack((
            torch.stack([ cos_h,  sin_h], dim=-1),
            torch.stack([-sin_h,  cos_h], dim=-1)
            ), dim=-2
        )  # [B, 2, 2]

        ref_traj_pos = torch.einsum('bgti,bij->bgtj', out_traj[..., :2], rot_mat) + cur_rear_pos[:, None, None, :]  # [B, G, T, 2]
        ref_traj_heading  = out_traj[...,  2] + cur_rear_heading[:, None, None]              # [B, G, T]
        # <------------ local to global end ------------->

        # init the loop info from the reference trajectory (global coordinate)
        ref_traj_pos = ref_traj_pos.reshape(BG, T, 2)                              # [BG, T, 2]
        ref_traj_heading = ref_traj_heading.reshape(BG, T)                         # [BG, T]
        rollout_center = [ref_traj_pos[:, 0, :]]                                   # List[[BG, 2]]
        rollout_heading = [ref_traj_heading[:, 0]]                                 # List[[BG]]
        rollout_speed = [cur_rear_speed.repeat_interleave(G, dim=0)]             # List[[BG]]

        forward_step  = 0
        closest_index = torch.zeros(BG, device=device, dtype=torch.long)  # [BG,]

        while forward_step < self.rollout_length - 1:  # while the last point is not reached
            # get the current local trajectory pos for PID control
            local_traj_pos = self.get_local_traj_pos(
                ref_traj_pos, closest_index, 
                rollout_center[-1], rollout_heading[-1]
            )  # [BG, T, 2]
            
            # compute the PID control actions (throttle, steer, brake)
            actions = self.batch_pid_controller.control_pid(
                local_pos=local_traj_pos, 
                speed=rollout_speed[-1]
            )  # [BG, 3] throttle, steer, brake

            # compute the kinematic model
            next_pos, next_headings, next_speeds = self.batch_kinematic_bicycle_model.forward(
                locations=rollout_center[-1],            # [BG, 2]
                headings=rollout_heading[-1],            # [BG,]
                speeds=rollout_speed[-1],                # [BG,]
                actions=actions                          # [BG, 3] throttle, steer, brake
            )

            rollout_center.append(next_pos)              # [BG, 2]
            rollout_heading.append(next_headings)        # [BG,]
            rollout_speed.append(next_speeds)            # [BG,]
            
            # --- update closest index & stall counter --------------------------------
            closest_index = self.find_closest_ref_pos(ref_traj_pos, next_pos)

            forward_step += 1
        
        rollout_center = torch.stack(rollout_center, dim=1).reshape(B, G, -1, 2)  # [B, G, Tr, 2]
        rollout_heading = torch.stack(rollout_heading, dim=1).reshape(B, G, -1)   # [B, G, Tr]
        rollout_speed = torch.stack(rollout_speed, dim=1).reshape(B, G, -1)       # [B, G, Tr]
        others_rollout = batch_others_rollout["others_rollout"]                   # [B, G, N, Tr, 5]
        others_vertices = batch_others_rollout["others_vertices"]                 # [B, G, N, Tr, 4, 2]

        # approximate the acceleration through forward finite differences.
        rollout_speed, rollout_acc, rollout_angular_vel, rollout_angular_acc = derive_kinematics(
            headings=rollout_heading, speed=rollout_speed, time_step=self.virtual_time_step
        )

        # vehicle shape
        center_shape = center_history_features[:, -1, CIDX["width"]:CIDX["length"] + 1]  # [B, 2]
        center_shape = center_shape.unsqueeze(1).expand(-1, G, -1)                       # [B, G, 2]

        center_vertices = compute_agents_vertices_torch(
            center=rollout_center,    # [B, G, Tr, 2]
            heading=rollout_heading,  # [B, G, Tr]
            shape=center_shape,       # [B, G, 2]
        )  # global coord, right-hand   [B, G, Tr, 4, 2]

        return {
            "center": rollout_center,                         # [B, G, Tr, 2]
            "heading": rollout_heading,                       # [B, G, Tr]
            "speed": rollout_speed,                           # [B, G, Tr]
            "acceleration": rollout_acc,                      # [B, G, Tr] 
            "angular_velocity": rollout_angular_vel,          # [B, G, Tr]
            "angular_acceleration": rollout_angular_acc,      # [B, G, Tr]
            "center_vertices": center_vertices,               # [B, G, Tr, 4, 2] 
            "others_vertices": others_vertices,               # [B, G, N, Tr, 4, 2]
            "others_rollout": others_rollout                  # [B, G, N, Tr, 5]
        }

    def get_local_traj_pos(self,
        ref_traj_pos: torch.Tensor,
        closest_index: torch.Tensor,
        current_pos: torch.Tensor,
        current_heading: torch.Tensor = None,
        future_len: int = 30
    ) -> torch.Tensor:
        """
        Extract future_len points from closest_index onward for each trajectory,
        padding with the trajectory's last point if not enough points remain.
        Then shift all points to be relative to closest_ref_pos.

        Args:
            ref_traj_pos: (G, T, 2), global trajectory
            closest_index: (G,), index of closest point on each trajectory
            current_pos: (G, 2), current position of the vehicle
            current_heading: (G,), current heading of the vehicle
            future_len: int, number of points to extract

        Returns:
            local_traj_pos: (G, future_len, 2), relative trajectory in local frame
        """
        G, T, _ = ref_traj_pos.shape
        device = ref_traj_pos.device

        # Create index offsets
        idx_offsets = torch.arange(future_len, device=device).unsqueeze(0)  # (1, future_len)
        idx = closest_index.unsqueeze(1) + idx_offsets  # (G, future_len)
        idx_clipped = idx.clamp(max=T - 1)  # (G, future_len)

        # Gather valid points
        batch_idx = torch.arange(G, device=device).unsqueeze(1).expand(-1, future_len)  # (G, future_len)
        traj_gathered = ref_traj_pos[batch_idx, idx_clipped]  # (G, future_len, 2)

        # Mask for padding (True if index exceeds bounds)
        padding_mask = idx >= T  # (G, future_len)
        padding_mask = padding_mask.unsqueeze(-1).expand(-1, -1, 2)  # (G, future_len, 2)

        # Get last point of each trajectory
        last_points = ref_traj_pos[:, -1:, :]  # (G, 1, 2)
        last_points = last_points.expand(-1, future_len, -1)  # (G, future_len, 2)

        # Replace out-of-bound positions with last point
        traj_padded = torch.where(padding_mask, last_points, traj_gathered)  # (G, future_len, 2)

        # Translate the trajectory to be relative to the current position
        local_traj_pos = traj_padded - current_pos.unsqueeze(1)  # (G, future_len, 2)
        # Rotate to the local frame using heading
        cos_h = torch.cos(current_heading)
        sin_h = torch.sin(current_heading)
        rot = torch.stack(
            (
                torch.stack((cos_h, -sin_h), dim=-1),
                torch.stack((sin_h,  cos_h), dim=-1),
            ),
            dim=-2
        )
        local_traj_pos = torch.matmul(local_traj_pos, rot)  # (G, future_len, 2)

        return local_traj_pos


    def find_closest_ref_pos(self, ref_traj_pos: torch.Tensor, next_pos: torch.Tensor):
        """
        For each of the G input positions in next_pos, find the closest point on the corresponding trajectory in ref_traj_pos.

        Args:
            ref_traj_pos: torch.Tensor of shape (G, T, 2), reference trajectories
            next_pos: torch.Tensor of shape (G, 2), query points

        Returns:
            closest_index: torch.Tensor of shape (G,), the index of the closest point along the trajectory
        """
        # Compute the squared distance between next_pos and each point in ref_traj_pos
        diff = ref_traj_pos - next_pos[:, None, :]     # (G, T, 2)
        dist_sq = (diff ** 2).sum(dim=-1)              # (G, T)

        # Find the index of the closest point
        closest_index = torch.argmin(dist_sq, dim=1)   # (G,)

        return closest_index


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
    forward_simulator = TrajectoryTracker(cfg)
    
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
