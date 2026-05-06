#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : trajectory_tracker.py
@Date    : 2025/05/24
'''
import torch

from rift.ego.forward_simulation.utils.adv_utils import EGO_IDX
from rift.ego.forward_simulation.utils.kinematics_utils import compute_agents_vertices_torch, derive_kinematics
from rift.ego.forward_simulation.utils.shape_utils import inflate_ego_shape_by_speed
from rift.ego.forward_simulation.other_agents_rollout import OTHERS_CONSTANT_ROLLOUT_PARADIGMS
from rift.ego.forward_simulation.track_propagate.batch_kinematic_bicycle_model import BatchKinematicBicycleModel
from rift.ego.forward_simulation.track_propagate.batch_pid_controller import BatchPIDController


class TrajectoryTracker():
    name = "TrajectoryTracker"
    requires_model = False
    """
    This class implements a trajectory tracking simulation paradigm.
    It is used to simulate the behavior of a vehicle that use the PID Controller 
    and the kinematic bicycle model for forward simulation given the specific trajectory.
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

    def to(self, device):
        target = torch.device(device)
        self.batch_pid_controller.to(target)
        self.batch_kinematic_bicycle_model.to(target)
        self.others_rollout_model.to(target)
        return self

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
        # Reset PID internal buffers per rollout to avoid cross-batch/chunk state leakage.
        self.batch_pid_controller.reset()
        
        ego_state = batch_data["ego_state"]  # [B, C1]
        trajectories = batch_data["traj"]    # [B, G, T, 2]

        B, G, T, _ = trajectories.shape
        device, dtype = trajectories.device, trajectories.dtype
        BG = B * G

        # prepend ego-origin as t=0 point (E2E method traj not including origin)
        zero0 = torch.zeros((B, G, 1, 2), device=device, dtype=dtype)
        trajectories = torch.cat([zero0, trajectories], dim=2)  # [B, G, T+1, 2]

        # <------------ local to global start ----------->
        cur_pos = ego_state[:, EGO_IDX["x"]:EGO_IDX["y"]+1]  # [B, 2]
        cur_heading = ego_state[:, EGO_IDX["h"]]             # [B]
        cur_speed = ego_state[:, EGO_IDX["speed"]]           # [B]

        cos_h = torch.cos(cur_heading)  # [B,]
        sin_h = torch.sin(cur_heading)
        rot_mat = torch.stack((
            torch.stack([ cos_h,  sin_h], dim=-1),
            torch.stack([-sin_h,  cos_h], dim=-1)
            ), dim=-2
        )  # [B, 2, 2]

        ref_traj = torch.einsum('bgti,bij->bgtj', trajectories, rot_mat) + cur_pos[:, None, None, :]  # [B, G, T+1, 2]
        # <------------ local to global end ------------->

        # init the loop info from the reference trajectory (global coordinate)
        ref_traj_pos = ref_traj.reshape(BG, T+1, 2)                # [BG, T+1, 2]
        rollout_center = [ref_traj_pos[:, 0, :]]                     # List[[BG, 2]]
        rollout_heading = [cur_heading.repeat_interleave(G, dim=0)]  # List[[BG]]
        rollout_speed = [cur_speed.repeat_interleave(G, dim=0)]      # List[[BG]]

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
    
        # vehicle shape with speed-aware inflation
        ego_shape = ego_state[:, EGO_IDX["width"]:EGO_IDX["length"] + 1]  # [B, 2]
        ego_shape = ego_shape.unsqueeze(1).expand(-1, G, -1)           # [B, G, 2]
        ego_shape_time = inflate_ego_shape_by_speed(
            base_shape=ego_shape,
            speed=rollout_speed,
        )  # [B, G, Tr, 2]

        ego_vertices = compute_agents_vertices_torch(
            center=rollout_center,    # [B, G, Tr, 2]
            heading=rollout_heading,  # [B, G, Tr]
            shape=ego_shape_time,     # [B, G, Tr, 2]
        )  # global coord, right-hand   [B, G, Tr, 4, 2]

        return {
            "center": rollout_center,                         # [B, G, Tr, 2]
            "heading": rollout_heading,                       # [B, G, Tr]
            "speed": rollout_speed,                           # [B, G, Tr]
            "acceleration": rollout_acc,                      # [B, G, Tr] 
            "angular_velocity": rollout_angular_vel,          # [B, G, Tr]
            "angular_acceleration": rollout_angular_acc,      # [B, G, Tr]
            "ego_vertices": ego_vertices,                     # [B, G, Tr, 4, 2] 
            "others_vertices": others_vertices,               # [B, G, N, Tr, 4, 2]
            "others_rollout": others_rollout,                 # [B, G, N, Tr, 5]
            "ref_traj": ref_traj,                             # [B, G, T+1, 2]
        }

    def get_local_traj_pos(self,
        ref_traj_pos: torch.Tensor,
        closest_index: torch.Tensor,
        current_pos: torch.Tensor,
        current_heading: torch.Tensor = None,
        future_len: int = 6  # e2e agent already downsamples waypoints to 2Hz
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
