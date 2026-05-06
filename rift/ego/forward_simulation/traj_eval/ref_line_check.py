#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : ref_line_check.py
@Date    : 2025/07/01
'''
import torch
from typing import Dict, Tuple

from rift.cbv.planning.forward_simulation.feature_builder.history_feature_builder import CIDX


def get_ref_line_info(batch_data: Dict, batch_mask: Dict, batch_rollout: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the signed lateral distance and heading error between each candidate
    trajectory and its corresponding reference line.

    Returns
    -------
    delta_dis   : torch.Tensor [B, G, T]
        Signed lateral distance (+ left, - right) w.r.t. the ref-line tangent.
    delta_angle : torch.Tensor [B, G, T]
        Heading error (candidate - ref-line) wrapped into (–π, π].
    """
    rollout_center = batch_rollout["center"]       # [B, G, T, 2]  (x, y)
    rollout_heading = batch_rollout["heading"]     # [B, G, T]  (heading angle)
    B, G, T = rollout_heading.shape

    global_route = batch_data["global_route"]      # [B, r_len, 3]  (x, y, z)
    ref_line_pos = global_route[:, :, :2]          # [B, r_len, 2]  (x, y)
    ref_line_angle = global_route[:, :, 2]         # [B, r_len]  (heading angle)

    ref_valid_mask = batch_mask["global_route"]    # [B, r_len]  (bool)

    # ----- flatten candidate positions for distance search -----
    cand_pos_flat = rollout_center.reshape(B, G * T, 2)         # [B, G*T, 2]

    # pairwise distance to all ref points (batched)
    # torch.cdist: ([B, M, 2], [B, N, 2]) -> [B, M, N]
    dist = torch.cdist(cand_pos_flat, ref_line_pos)             # [B, G*T, r_len]

    # apply mask: invalid ref points get huge distance
    if ref_valid_mask is not None:
        dist = dist.masked_fill(~ref_valid_mask.unsqueeze(1), 1e6)

    # nearest indices on the ref line for each candidate point
    closest_idx = dist.argmin(dim=-1)                           # [B, G*T]

    # gather closest ref positions and angles
    idx_pos = closest_idx.unsqueeze(-1).expand(-1, -1, 2)       # [B, G*T, 2]
    closest_pos = torch.gather(ref_line_pos, 1, idx_pos)        # [B, G*T, 2]

    closest_ang = torch.gather(ref_line_angle, 1, closest_idx)  # [B, G*T]

    # reshape back to [B, G, T, ...]
    closest_pos = closest_pos.view(B, G, T, 2)                  # [B, G, T, 2]
    closest_ang = closest_ang.view(B, G, T)                     # [B, G, T]

    # ----- heading error -----
    cand_ang = rollout_heading                                  # [B, G, T]
    angle_diff = cand_ang - closest_ang
    delta_angle = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))  # wrap to (–π, π]

    # ----- signed lateral distance (left positive, right negative) -----
    rel_vec = rollout_center - closest_pos                      # [B, G, T, 2]
    tan_dir = torch.stack((torch.cos(closest_ang), torch.sin(closest_ang)), dim=-1)  # [B, G, T, 2]

    # Note: use (rel × tan)_z; then apply minus to match original sign convention
    cross_z = rel_vec[..., 0] * tan_dir[..., 1] - rel_vec[..., 1] * tan_dir[..., 0]  # [B, G, T]
    delta_dis = -cross_z

    return delta_dis, delta_angle  # [B, G, T], [B, G, T]