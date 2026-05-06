#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : utils.py
@Date    : 2025/06/09
'''
import os
import shapely
import torch
from threading import Lock
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
from concurrent.futures import ThreadPoolExecutor

from nuplan_plugin.maps.maps_datatypes import SemanticMapLayer


def longitudinal_division_points(center_vertices: torch.Tensor) -> torch.Tensor:
    """
    Compute three equally-spaced longitudinal division points for every box.

    Args
    ----
    center_vertices : Tensor[B, G, Tr, 4, 2]
        Vertices ordered (FL, RL, RR, FR).

    Returns
    -------
    Tensor[B, G, Tr, 3, 2]
        Points at 1/4, 1/2, 3/4 of the box length measured
        from rear-center toward front-center.
    """
    # compute the center points of the front and rear edges
    front_center = 0.5 * (center_vertices[..., 0, :] + center_vertices[..., 3, :])  # FL + FR
    rear_center  = 0.5 * (center_vertices[..., 1, :] + center_vertices[..., 2, :])  # RL + RR

    # verctor from rear-center to front-center
    vec = front_center - rear_center                      # [...,   2]

    # 3. create fractions for division points
    fractions = torch.tensor([0.25, 0.5, 0.75],
                             dtype=center_vertices.dtype,
                             device=center_vertices.device)      # [3]

    # broadcast fractions to match the shape of the output
    # rear_center[..., None, :] : [..., 1, 2]
    # fractions[None, None, None, :, None] : [1,1,1,3,1]
    pts = rear_center.unsqueeze(-2) + \
          fractions.view((1,) * (center_vertices.ndim - 2) + (3, 1)) * vec.unsqueeze(-2)

    return pts # [B, G, Tr, 3, 2]


def get_off_road_matrix(
    batch_data,
    batch_rollout,
    majority_k = 2  # at least k points must be off-road to consider the vehicle off-road
) -> torch.BoolTensor:
    """
    Build a [B, G, T] Boolean mask on GPU.
    True  → the centre vehicle is off-road at that (b, g, t).
    False → the point lies inside at least one drivable polygon.
    The B batches are processed in parallel threads.
    """
    batch_rollout_ego_vertices = batch_rollout["ego_vertices"]  # [B, G, T, 4, 2] 
    batch_map_polys         = batch_data["map_polys"]             # list[Dict]
    B, G, T, _, _           = batch_rollout_ego_vertices.shape
    device                  = batch_rollout_ego_vertices.device
    batch_division_points   = longitudinal_division_points(batch_rollout_ego_vertices)  # [B, G, T, 3, 2]

    # Start with the pessimistic assumption: everything is off-road
    off_road_matrix = torch.ones((B, G, T), dtype=torch.bool, device=device)
    division_points_np = batch_division_points.cpu().view(B, -1, 2).numpy()  # [B, G*T*3, 2]
    
    # Cache unions for identical token_id sets across batches; writes are locked, reads are lock-free
    computed_unions = {}
    computed_unions_lock = Lock()

    # process each batch in parallel
    def _process_one(b_idx: int) -> torch.Tensor:
        """
        Returns a CPU BoolTensor of length G*T.
        True  → off-road ; False → on-road.
        None  → this map has no drivable surface (leave defaults).
        """
        # 1) collect polygons for this map
        drivable_polys = []
        token_ids = set() # to track unique token_ids

        # Generate the token_ids_tuple early, so we can check for cache before processing polygons

        for token_id in batch_map_polys[b_idx].keys():
            token_ids.add(token_id)  # Collect unique token_ids
                
        token_ids_tuple = tuple(sorted(token_ids))  # Sort to create a hashable key

        cached_union = computed_unions.get(token_ids_tuple)

        if cached_union is None:
            # If not, construct the polygons and compute the union
            for obj in batch_map_polys[b_idx].values():
                poly = obj["polygon"]
                if isinstance(poly, Polygon):
                    drivable_polys.append(poly)
                elif isinstance(poly, MultiPolygon):
                    drivable_polys.extend(list(poly.geoms))
            
            if not drivable_polys:
                # No drivable polygons found, return None
                return None

            # Compute the union and cache it
            union = unary_union(drivable_polys)  # type: Polygon
            with computed_unions_lock:
                # Double-check in case another thread stored it while we were computing
                computed_unions.setdefault(token_ids_tuple, union)
        else:
            union = cached_union

        # 3) extract rollout center points for this batch
        pts = division_points_np[b_idx]  # shape = [G*T*3, 2]
        # 4) check if points are inside the union polygon
        inside = shapely.contains_xy(
            union, pts[:, 0], pts[:, 1]
        ) # ndarray[bool]
        # 5) reshape the inside mask to [G, T, 3] and check majority
        off = (~inside).reshape(G, T, 3)  # reshape to [G, T, 3]
        majority_off = (off.sum(axis=-1) >= majority_k) # [G, T]  # True if majority of points are off-road

        # 6) reshape the result to [G, T] and return as a BoolTensor
        return torch.from_numpy(majority_off.ravel())      # BoolTensor, shape [G*T]

    # -------- ThreadPool run threads --------------------
    max_workers = min(os.cpu_count() or 1, 32)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_process_one, range(B)))  # order preserved

    # -------- write back to GPU ------------------------------
    for b_idx, mask in enumerate(results):
        if mask is None:
            continue  # already all-True
        off_road_matrix[b_idx].view(-1).copy_(
            mask.to(device, non_blocking=True)
        )

    return off_road_matrix  # [B, G, T]  True ⇔ off-road
