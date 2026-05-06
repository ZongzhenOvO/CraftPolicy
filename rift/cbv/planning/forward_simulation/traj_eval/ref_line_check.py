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
    rollout_center = batch_rollout["center"]     # [B, G, T, 2]  (x, y)
    rollout_heading = batch_rollout["heading"]   # [B, G, T]  (heading angle)
    ref_line_pos = batch_data["ref_pos"]         # [B, R, Tref, 2]  (x, y)
    ref_line_angle = batch_data["ref_ang"]       # [B, R, Tref]  (heading angle)
    ref_line_pos_mask = batch_mask["ref_pos"]    # [B, R, Tref]  mask for reference lines
    ref_line_angle_mask = batch_mask["ref_ang"]  # [B, R, Tref]  mask for reference lines


    B, G, T, _ = rollout_center.shape
    _, R, _, _ = ref_line_pos.shape
    assert G % R == 0, "G must be divisible by R."
    M = G // R

    valid_mask = (ref_line_pos_mask & ref_line_angle_mask).unsqueeze(2).expand(-1, -1, M * T, -1)  # [B, R, M*T, Tref]

    center_hist_feats = batch_data["center_hist_feats"]                             # [B, Th, C1]
    cur_rear_pos = center_hist_feats[:, -1, CIDX["rear_x"]:CIDX["rear_y"] + 1]      # [B, 2]  (x, y)
    cur_rear_heading = center_hist_feats[:, -1, CIDX["rear_h"]]                     # [B]  (heading angle)
    
    # <------------ global to local start ----------->
    cos_h, sin_h = torch.cos(cur_rear_heading), torch.sin(cur_rear_heading)         # [B]
    rot_mat = torch.stack((
                torch.stack([ cos_h, -sin_h ], dim=-1),
                torch.stack([ sin_h,  cos_h ], dim=-1)
            ), dim=-2)                                                              # [B, 2, 2]
    
    diff_global = rollout_center - cur_rear_pos[:, None, None, :]                   # [B, G, T, 2]
    rollout_pos_local = torch.einsum('bgti,bij->bgtj', diff_global, rot_mat)        # [B, G, T, 2]
    rollout_heading_local = rollout_heading - cur_rear_heading[:, None, None]       # [B, G, T]
    # <------------ global to local end ----------->

    # find the closest ref-line point for every candidate trajectory
    rollout_pos_local   = rollout_pos_local.view(B, R, M, T, 2)                       # [B, R, M, T, 2]
    rollout_heading_local = rollout_heading_local.view(B, R, M, T)                    # [B, R, M, T]

    cand_pos_flat = rollout_pos_local.reshape(B, R, M * T, 2)                         # [B, R, M*T, 2]

    dist = torch.cdist(cand_pos_flat, ref_line_pos)                                   # [B, R, M*T, Tref]
    # apply valid mask to the distance matrix
    dist.masked_fill_(~valid_mask, 1e6)
    closest_idx = dist.argmin(dim=-1)                                                 # [B, R, M*T]

    closest_ang = ref_line_angle.gather(2, closest_idx)                               # [B, R, M*T]
    closest_ang = closest_ang.view(B, R, M, T)                                        # [B, R, M, T]

    idx_pos = closest_idx.unsqueeze(-1).expand(-1, -1, -1, 2)                         # [B, R, M*T, 2]
    closest_pos = ref_line_pos.gather(2, idx_pos)                                     # [B, R, M*T, 2]
    closest_pos = closest_pos.view(B, R, M, T, 2)                                     # [B, R, M, T, 2]

    # compute the signed lateral distance and heading error
    cand_ang = rollout_heading_local                                                  # [B, R, M, T]
    angle_diff = cand_ang - closest_ang                                               # [B, R, M, T]
    delta_angle = torch.atan2(torch.sin(angle_diff),
                            torch.cos(angle_diff))  # wrap (–π,π]

    cand_pos = rollout_pos_local                                                      # [B, R, M, T, 2]
    rel_vec = cand_pos - closest_pos                                                  # [B, R, M, T, 2]

    tan_dir = torch.stack((torch.cos(closest_ang),
                        torch.sin(closest_ang)), dim=-1)                              # [B, R, M, T, 2]

    cross_z = rel_vec[..., 0]*tan_dir[..., 1] - rel_vec[..., 1]*tan_dir[..., 0]

    delta_dis = -cross_z  # sign convention                                           # [B, R, M, T]

    delta_dis   = delta_dis.view(B, G, T)
    delta_angle = delta_angle.view(B, G, T)
    return delta_dis, delta_angle  # [B, G, T], [B, G, T]