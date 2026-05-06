#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : utils.py
@Date    : 2025/07/11
'''


import torch

from rift.gym_carla.utils.common import normalize_angle_torch


def convert_to_global_coordinates(
    others_rollout_pred: torch.Tensor,  # [BG, N, T + 1, 5]
    origin: torch.Tensor,  # [BG, 1, 1, 2]
    angle: torch.Tensor,  # [BG, 1, 1, 1]
):
    """
    Convert the predicted trajectories of the other agents to the global coordinate system.

    Parameters
    ----------
    others_rollout_pred: torch.Tensor
        The predicted trajectories of the other agents in local coordinates.

    Returns
    -------
    torch.Tensor
        The predicted trajectories of the other agents in global coordinates.
    """
    cos_h = torch.cos(angle.squeeze())  # [BG,]
    sin_h = torch.sin(angle.squeeze())  # [BG,]
    rot_mat = torch.stack((
        torch.stack([cos_h, sin_h], dim=-1),
        torch.stack([-sin_h, cos_h], dim=-1)
    ), dim=-2)  # [BG, 2, 2]

    # Apply rotation and translation to convert to global coordinates
    global_others_pos = torch.einsum(
        'bnti,bij->bntj', 
        others_rollout_pred[..., :2], 
        rot_mat
    ) + origin  # [BG, N, T + 1, 2]
    global_others_heading = others_rollout_pred[..., 2:3] + angle  # [BG, N, T + 1, 1]
    global_others_vel = torch.einsum(
        'bnti,bij->bntj', 
        others_rollout_pred[..., 3:5], 
        rot_mat
    )  # [BG, N, T + 1, 2]

    global_others_pred = torch.cat(
        (global_others_pos, normalize_angle_torch(global_others_heading), global_others_vel), 
        dim=-1
    )  # [BG, N, T + 1, 5]

    return global_others_pred
