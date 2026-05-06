#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : perfect_tracker.py
@Date    : 2025/05/24
'''

import torch

from rift.ego.forward_simulation.utils.adv_utils import EGO_IDX
from rift.ego.forward_simulation.utils.kinematics_utils import compute_agents_vertices_torch, derive_kinematics
from rift.ego.forward_simulation.utils.shape_utils import inflate_ego_shape_by_speed
from rift.ego.forward_simulation.other_agents_rollout import OTHERS_CONSTANT_ROLLOUT_PARADIGMS
from rift.ego.forward_simulation.track_propagate.batch_kinematic_bicycle_model import BatchKinematicBicycleModel
from rift.ego.forward_simulation.track_propagate.batch_pid_controller import BatchPIDController


class PerfectTracker:
    name = "PerfectTracker"
    requires_model = False
    """
    Perfectly follows the provided reference trajectory (no control errors).
    """

    def __init__(self, cfg):
        self.rollout_length = cfg.rollout_horizon + 1  # include current step
        self.infer_interval = cfg.infer_interval
        self.virtual_time_step = cfg.virtual_time_step
        self.batch_pid_controller = BatchPIDController()
        self.batch_kinematic_bicycle_model = BatchKinematicBicycleModel(self.virtual_time_step)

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
        batch_others_rollout = self.others_rollout_model.batch_others_rollout(batch_data, batch_mask)
        return self.batch_center_rollout(batch_data, batch_mask, batch_others_rollout)

    def batch_center_rollout(self, batch_data, batch_mask, batch_others_rollout):
        ego_state = batch_data["ego_state"]     # [B, C]
        trajectories = batch_data["traj"]       # [B, G, T, 2] local frame

        B, G, T, _ = trajectories.shape
        device, dtype = trajectories.device, trajectories.dtype

        # prepend ego-origin as t=0 point (E2E method traj not including origin)
        zero0 = torch.zeros((B, G, 1, 2), device=device, dtype=dtype)
        trajectories = torch.cat([zero0, trajectories], dim=2)  # [B, G, T+1, 2]
        traj_len = trajectories.shape[2]  # includes origin

        # Local -> global transform using current ego pose
        cur_pos = ego_state[:, EGO_IDX["x"]:EGO_IDX["y"] + 1]   # [B, 2]
        cur_heading = ego_state[:, EGO_IDX["h"]]                  # [B]
        cos_h = torch.cos(cur_heading)
        sin_h = torch.sin(cur_heading)
        rot_mat = torch.stack(
            (
                torch.stack([cos_h, sin_h], dim=-1),
                torch.stack([-sin_h, cos_h], dim=-1),
            ),
            dim=-2,
        )  # [B, 2, 2]

        ref_traj = torch.einsum("bgti,bij->bgtj", trajectories, rot_mat) + cur_pos[:, None, None, :]  # [B, G, T+1, 2]

        # Build reference headings from finite differences (seeded with current heading)
        ref_traj_heading = torch.zeros(B, G, traj_len, device=device, dtype=ref_traj.dtype)
        ref_traj_heading[:, :, 0] = cur_heading.unsqueeze(1)
        if traj_len > 1:
            delta = ref_traj[:, :, 1:] - ref_traj[:, :, :-1]
            ref_traj_heading[:, :, 1:] = torch.atan2(delta[..., 1], delta[..., 0])

        # Pad if provided horizon is shorter than rollout_length
        if traj_len < self.rollout_length:
            pad = self.rollout_length - traj_len
            last_pos = ref_traj[:, :, -1:]
            last_head = ref_traj_heading[:, :, -1:]
            ref_traj = torch.cat([ref_traj, last_pos.expand(-1, -1, pad, -1)], dim=2)
            ref_traj_heading = torch.cat([ref_traj_heading, last_head.expand(-1, -1, pad)], dim=2)

        rollout_center = ref_traj[:, :, :self.rollout_length]          # [B, G, Tr, 2]
        rollout_heading = ref_traj_heading[:, :, :self.rollout_length]     # [B, G, Tr]
        others_rollout = batch_others_rollout["others_rollout"]           # [B, G, N, Tr, 5]
        others_vertices = batch_others_rollout["others_vertices"]         # [B, G, N, Tr, 4, 2]

        rollout_speed, rollout_acc, rollout_angular_vel, rollout_angular_acc = derive_kinematics(
            headings=rollout_heading, positions=rollout_center, time_step=self.virtual_time_step
        )

        # Speed-aware ego shape
        ego_shape = ego_state[:, EGO_IDX["width"]:EGO_IDX["length"] + 1]
        ego_shape = ego_shape.unsqueeze(1).expand(-1, G, -1)                # [B, G, 2]
        ego_shape_time = inflate_ego_shape_by_speed(base_shape=ego_shape, speed=rollout_speed)

        ego_vertices = compute_agents_vertices_torch(
            center=rollout_center,
            heading=rollout_heading,
            shape=ego_shape_time,
        )

        return {
            "center": rollout_center,
            "heading": rollout_heading,
            "speed": rollout_speed,
            "acceleration": rollout_acc,
            "angular_velocity": rollout_angular_vel,
            "angular_acceleration": rollout_angular_acc,
            "ego_vertices": ego_vertices,
            "others_vertices": others_vertices,
            "others_rollout": others_rollout,
            "ref_traj": ref_traj
        }
