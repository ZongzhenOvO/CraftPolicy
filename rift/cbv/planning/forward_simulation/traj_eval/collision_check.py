#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : collision_checker.py
@Date    : 2025/07/01
'''
import torch
from typing import Dict

def get_collision_matrix(batch_rollout: Dict, batch_mask: Dict) -> torch.BoolTensor:
    """
    Batched Separating-Axis-Theorem collision test for rectangular footprints.

    Parameters
    ----------
    batch_rollout : Dict
        "center_vertices" : (B, G, T, 4, 2)  # ego / centre vehicle
        "others_vertices" : (B, G, N, T, 4, 2)  # N neighbouring vehicles
    batch_mask : Dict
        "others_act"      : (B, G, N) or (B, N)  # validity mask for neighbours

    Returns
    -------
    torch.BoolTensor
        collision_matrix : (B, G, T)
            True iff centre polygon intersects with *any* neighbour at t.
    """
    centres = batch_rollout["center_vertices"]          # (B,G,T,4,2)
    others  = batch_rollout["others_vertices"]          # (B,G,N,T,4,2)

    B, G, T, _, _      = centres.shape
    _, _, N, To, _, _  = others.shape
    assert To == T, "centre and neighbour sequences must share identical T"

    # ------------------------------------------------------------------
    # construct/expand neighbour validity mask  ->  (B, G, N, 1)
    # ------------------------------------------------------------------
    mask_raw = batch_mask["others_act"].bool()          # (B,N) or (B,G,N)
    if mask_raw.dim() == 2:                             # (B,N)  → broadcast G
        mask_raw = mask_raw.unsqueeze(1).expand(-1, G, -1)
    elif mask_raw.dim() != 3:
        raise ValueError("'others_act' must be (B,N) or (B,G,N)")
    valid_mask = mask_raw.unsqueeze(-1)                 # (B,G,N,1)

    # result container
    collision_matrix = torch.zeros((B, G, T),
                                   dtype=torch.bool,
                                   device=centres.device)
    if N == 0:      # no neighbours at all
        return collision_matrix

    # ------------------------------------------------------------------
    # auxiliary constants
    # ------------------------------------------------------------------
    eps     = 1.0e-8
    unit_x  = torch.tensor([1.0, 0.0], dtype=centres.dtype,
                           device=centres.device)       # (2,)

    # ------------------------------------------------------------------
    # SAT per time-step
    # ------------------------------------------------------------------
    for t in range(T):
        # --------------------------------------------------------------
        # 0) polygons at this frame
        # --------------------------------------------------------------
        p1 = centres[:, :,      t]            # (B,G,       4,2)
        p2 = others[:,  :, :,  t]             # (B,G,N,     4,2)

        # --------------------------------------------------------------
        # 1) edge vectors (v_{i+1}-v_i) and their normals
        # --------------------------------------------------------------
        e1 = torch.roll(p1, shifts=-1, dims=2) - p1            # (B,G,4,2)
        e2 = torch.roll(p2, shifts=-1, dims=3) - p2            # (B,G,N,4,2)

        # replace zero-length edges with a dummy axis to avoid div-/nan
        e1 = torch.where(e1.norm(dim=-1, keepdim=True) < eps, unit_x, e1)
        e2 = torch.where(e2.norm(dim=-1, keepdim=True) < eps, unit_x, e2)

        # normals: (-y, x)
        n1 = torch.stack((-e1[..., 1], e1[..., 0]), dim=-1)    # (B,G,   4,2)
        n2 = torch.stack((-e2[..., 1], e2[..., 0]), dim=-1)    # (B,G,N,4,2)

        # --------------------------------------------------------------
        # 2) 8 separating axes per (B,G,N)
        # --------------------------------------------------------------
        n1_exp = n1.unsqueeze(2).expand(-1, -1, N, -1, -1)     # (B,G,N,4,2)
        axes   = torch.cat((n1_exp, n2), dim=3)                # (B,G,N,8,2)

        # --------------------------------------------------------------
        # 3) dot-project polygons on every axis
        # --------------------------------------------------------------
        p1_exp = p1.unsqueeze(2).expand(-1, -1, N, -1, -1)     # (B,G,N,4,2)

        proj1 = torch.einsum('bgnkd,bgnvd->bgnkv', axes, p1_exp)  # centre
        proj2 = torch.einsum('bgnkd,bgnvd->bgnkv', axes, p2)      # neighbour

        min1 = proj1.min(dim=-1).values                         # (B,G,N,8)
        max1 = proj1.max(dim=-1).values
        min2 = proj2.min(dim=-1).values
        max2 = proj2.max(dim=-1).values

        # --------------------------------------------------------------
        # 4) SAT overlap check
        # --------------------------------------------------------------
        overlap   = (max1 >= min2) & (max2 >= min1)             # (B,G,N,8)
        coll_pair = overlap.all(dim=-1)                         # (B,G,N)

        coll_pair &= valid_mask.squeeze(-1)                     # drop invalid N

        # --------------------------------------------------------------
        # 5) aggregate across N neighbours
        # --------------------------------------------------------------
        collision_matrix[:, :, t] = coll_pair.any(dim=2)        # (B,G)

    return collision_matrix  # [B, G, T]