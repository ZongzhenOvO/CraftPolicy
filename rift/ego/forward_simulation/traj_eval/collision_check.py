#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : collision_checker.py
@Date    : 2025/07/01
'''
import torch
from typing import Dict, Optional


def get_collision_matrix(batch_rollout: Dict, batch_mask: Dict, time_horizon: Optional[int] = None) -> torch.BoolTensor:
    """
    Batched Separating-Axis-Theorem collision test for rectangular footprints.

    Parameters
    ----------
    batch_rollout : Dict
        "ego_vertices" : (B, G, T, 4, 2)  # ego / centre vehicle
        "others_vertices" : (B, G, N, T, 4, 2)  # N neighbouring vehicles
    batch_mask : Dict
        "others_act"      : (B, G, N) or (B, N)  # validity mask for neighbours
    time_horizon : int, optional
        Maximum number of future timesteps considered for collision checking.
        Collisions beyond this horizon are ignored. If None, all timesteps
        are considered.

    Returns
    -------
    torch.BoolTensor
        collision_matrix : (B, G, T_eff)
            Boolean collision indicator. True if the ego vehicle collides with
            at least one valid neighbouring vehicle at the corresponding timestep.
    """
    centres = batch_rollout["ego_vertices"]       # (B, G, T, 4, 2)
    others  = batch_rollout["others_vertices"]    # (B, G, N, T, 4, 2)

    B, G, T, _, _ = centres.shape
    _, _, N, _, _, _ = others.shape

    # --------------------------------------------------------------
    # determine effective time horizon
    # --------------------------------------------------------------
    if time_horizon is None:
        T_eff = T
    else:
        T_eff = min(time_horizon, T)

    centres = centres[:, :, :T_eff]
    others  = others[:, :, :, :T_eff]

    # --------------------------------------------------------------
    # construct neighbour validity mask -> (B, G, N)
    # --------------------------------------------------------------
    mask_raw = batch_mask["others_act"].bool()     # (B, N) or (B, G, N)
    if mask_raw.dim() == 2:
        mask_raw = mask_raw.unsqueeze(1).expand(-1, G, -1)
    elif mask_raw.dim() != 3:
        raise ValueError("'others_act' must have shape (B, N) or (B, G, N)")

    valid_mask = mask_raw                          # (B, G, N)

    # keep the original time axis for output
    collision_matrix = torch.zeros(
        (B, G, T),
        dtype=torch.bool,
        device=centres.device,
    )

    if N == 0:
        return collision_matrix

    # --------------------------------------------------------------
    # SAT collision test per timestep
    # --------------------------------------------------------------
    eps    = 1e-8
    unit_x = torch.tensor(
        [1.0, 0.0],
        dtype=centres.dtype,
        device=centres.device,
    )

    for t in range(T_eff):
        p1 = centres[:, :, t]          # (B, G, 4, 2)
        p2 = others[:, :, :, t]        # (B, G, N, 4, 2)

        # edge vectors
        e1 = torch.roll(p1, shifts=-1, dims=2) - p1
        e2 = torch.roll(p2, shifts=-1, dims=3) - p2

        e1 = torch.where(e1.norm(dim=-1, keepdim=True) < eps, unit_x, e1)
        e2 = torch.where(e2.norm(dim=-1, keepdim=True) < eps, unit_x, e2)

        # separating axes (normals)
        n1 = torch.stack((-e1[..., 1], e1[..., 0]), dim=-1)   # (B, G, 4, 2)
        n2 = torch.stack((-e2[..., 1], e2[..., 0]), dim=-1)   # (B, G, N, 4, 2)

        axes = torch.cat(
            (n1.unsqueeze(2).expand(-1, -1, N, -1, -1), n2),
            dim=3,
        )                                                     # (B, G, N, 8, 2)

        p1_exp = p1.unsqueeze(2).expand(-1, -1, N, -1, -1)

        proj1 = torch.einsum("bgnkd,bgnvd->bgnkv", axes, p1_exp)
        proj2 = torch.einsum("bgnkd,bgnvd->bgnkv", axes, p2)

        min1, max1 = proj1.min(dim=-1).values, proj1.max(dim=-1).values
        min2, max2 = proj2.min(dim=-1).values, proj2.max(dim=-1).values

        overlap = (max1 >= min2) & (max2 >= min1)             # (B, G, N, 8)
        coll_pair = overlap.all(dim=-1) & valid_mask          # (B, G, N)

        collision_matrix[:, :, t] = coll_pair.any(dim=2)

    return collision_matrix  # (B, G, T_eff)