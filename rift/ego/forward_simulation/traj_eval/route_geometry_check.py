import os
import numpy as np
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


def get_center_deviation_matrix(
    batch_data,
    batch_rollout,
    off_road_matrix: torch.BoolTensor,
    off_lane_connector_matrix: torch.BoolTensor,
    lateral_dist: torch.Tensor,
    safe_threshold = 0.0,
    softener = 1.0
) -> tuple[torch.Tensor, torch.BoolTensor, torch.BoolTensor]:
    """
    Build a [B, G, T] float tensor on GPU representing the center deviation ratio.
    First return: float in [0.0, 1.0], where 0.0 means inside safe zone,
    and 1.0 means outside lane boundaries.
    Second return: Boolean mask where True means the vehicle is in the opposite lane.
    The B batches are processed in parallel threads.
    Third return: Boolean mask where True means the vehicle is in the emergency lane.
    """
    batch_map_polys = batch_data["map_polys"]  # [B][Dict]
    rollout_center = batch_rollout["center"]   # [B, G, T, 2]  (x, y)
    ego_status = batch_data['ego_status']      # List[Dict], len B

    B, G, T, _ = rollout_center.shape
    device = rollout_center.device
    dtype = rollout_center.dtype

    emergency = torch.tensor(
        [bool(status["emergency"]) for status in ego_status],
        device=device,
        dtype=torch.bool,
    ).view(B, 1, 1)  # [B, 1, 1]

    center_dev_ratio_matrix = torch.ones((B, G, T), device=device, dtype=dtype)
    opposite_lane_matrix = torch.zeros((B, G, T), device=device, dtype=torch.bool)
    global_route_matrix = torch.zeros((B, G, T), device=device, dtype=torch.bool)

    # On-road but inside junction/connector → use provided lateral_dist to compute deviation
    on_connector = (~off_road_matrix) & (~off_lane_connector_matrix)  # [B, G, T]
    violation_len = max(2.0 - safe_threshold, 1e-6)  # assume default 4m width
    ratio_connector = torch.clamp(
        (lateral_dist.abs() - safe_threshold) / violation_len * softener,
        min=0.0,
        max=1.0,
    )  # [B, G, T]
    center_dev_ratio_matrix[on_connector] = ratio_connector[on_connector]

    # Only evaluate lane-center deviation for points that are on road and off connector
    inside_lane = (~off_road_matrix) & off_lane_connector_matrix  # [B, G, T]

    # CPU-side heavy lifting is parallelized per batch to keep GPU idle time low
    rollout_center_np = rollout_center.cpu().numpy()  # [B, G, T, 2]
    inside_lane_np = inside_lane.cpu().numpy()        # [B, G, T]

    def _process_batch(b_idx: int):
        """
        Process a single batch index in CPU space for parallel execution.

        This helper is mapped over all batch indices via ThreadPoolExecutor.
        It computes, for the b_idx-th batch:
        - the flattened indices of rollout centers that lie inside lanes,
        - the corresponding center deviation ratios,
        - and flags indicating whether each point is on an opposite lane.

        Returns:
            None: if no rollout points in this batch lie inside lanes.
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: (idx_flat, ratios, opp_flags, emergency_flags),
                where idx_flat contains flattened indices into the [G, T] grid,
                ratios are float32 deviation ratios in [0.0, 1.0],
                and opp_flags are boolean opposite-lane indicators.
        """
        mask_flat = inside_lane_np[b_idx].reshape(-1)
        if not mask_flat.any():
            return None

        # Build STRtree of centerlines for fast nearest-neighbor lookup
        centerlines = []
        widths = []
        opposites = []
        global_route = []
        for obj in batch_map_polys[b_idx].values():
            centerlines.append(obj["centerline"])
            widths.append(obj["width"])
            opposites.append(obj["opposite_lane"])
            global_route.append(obj["global_route_lane"])
        
        # build tree
        tree = shapely.STRtree(centerlines)
        coords = rollout_center_np[b_idx].reshape(-1, 2)[mask_flat]
        pts_geom = shapely.points(coords[:, 0], coords[:, 1])

        indices, distances = tree.query_nearest(
            pts_geom,
            all_matches=False,
            return_distance=True
        )

        tree_idx = np.asarray(indices[1], dtype=np.int64)
        distances = np.asarray(distances, dtype=np.float32)

        widths_arr = np.asarray(widths, dtype=np.float32)
        opp_arr = np.asarray(opposites, dtype=np.bool_)
        global_route_arr = np.asarray(global_route, dtype=np.bool_)

        chosen_widths = widths_arr[tree_idx]
        violation_len = np.maximum(chosen_widths * 0.5 - safe_threshold, 1e-6)
        ratios = np.clip(
            (np.asarray(distances, dtype=np.float32) - safe_threshold) / violation_len * softener,
            0.0,
            1.0,
        ).astype(np.float32)

        opp_flags = opp_arr[tree_idx]
        global_route_flags = global_route_arr[tree_idx]

        idx_flat = np.nonzero(mask_flat)[0]
        return idx_flat, ratios, opp_flags, global_route_flags

    max_workers = min(os.cpu_count() or 1, 32)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_process_batch, range(B)))

    for b_idx, res in enumerate(results):
        if res is None:
            continue
        idx_flat, ratios, opp_flags, global_route_flags = res
        idx_tensor = torch.as_tensor(idx_flat, device=device)
        center_dev_ratio_matrix[b_idx].view(-1)[idx_tensor] = torch.as_tensor(ratios, device=device, dtype=dtype)
        opposite_lane_matrix[b_idx].view(-1)[idx_tensor] = torch.as_tensor(opp_flags, device=device)
        global_route_matrix[b_idx].view(-1)[idx_tensor] = torch.as_tensor(global_route_flags, device=device)

    emergency_lane_matrix = emergency & global_route_matrix

    return center_dev_ratio_matrix, opposite_lane_matrix, emergency_lane_matrix


def get_road_matrix(
    batch_data,
    batch_rollout,
    majority_k = 2  # at least k points must be off-road to consider the vehicle off-road
):
    """
    Build two [B, G, T] Boolean masks on GPU.
    First return: True → the centre vehicle is off-road (lanes + connectors).
    Second return: True → the centre vehicle is off any lane connector.
    The B batches are processed in parallel threads.
    """
    batch_rollout_ego_vertices = batch_rollout["ego_vertices"]         # [B, G, T, 4, 2] 
    batch_map_polys = batch_data["map_polys"]                          # [B][Dict]

    B, G, T, _, _           = batch_rollout_ego_vertices.shape
    device                  = batch_rollout_ego_vertices.device
    batch_division_points   = longitudinal_division_points(batch_rollout_ego_vertices)  # [B, G, T, 3, 2]

    # Start with the pessimistic assumption: everything is off-road
    off_road_matrix = torch.ones((B, G, T), dtype=torch.bool, device=device)
    off_lane_connector_matrix = torch.ones((B, G, T), dtype=torch.bool, device=device)
    division_points_np = batch_division_points.cpu().view(B, -1, 2).numpy()  # [B, G*T*3, 2]
    
    # Cache unions for identical token_id sets across batches; writes are locked, reads are lock-free
    computed_unions = {}
    computed_unions_lock = Lock()

    # process each batch in parallel
    def _process_one(b_idx: int):
        """
        Returns CPU BoolTensors (off_road, off_connector), both length G*T.
        Either entry can be None if its polygons are missing.
        """

        token_ids = tuple(sorted(batch_map_polys[b_idx].keys()))
        cached = computed_unions.get(token_ids)
        if cached is None:
            drivable_polys = []
            lane_connector_polys = []
            for obj in batch_map_polys[b_idx].values():
                poly = obj["polygon"]
                if isinstance(poly, Polygon):
                    targets = [poly]
                elif isinstance(poly, MultiPolygon):
                    targets = list(poly.geoms)
                else:
                    targets = []
                if not targets:
                    continue
                
                drivable_polys.extend(targets)
                if obj.get("type") == SemanticMapLayer.LANE_CONNECTOR:
                    lane_connector_polys.extend(targets)
            
            if not drivable_polys:
                return None

            union = unary_union(drivable_polys)
            connector_union = unary_union(lane_connector_polys) if lane_connector_polys else None
            with computed_unions_lock:
                # Double-check in case another thread stored it while we were computing
                cached_after = computed_unions.get(token_ids)
                if cached_after is None:
                    computed_unions[token_ids] = (union, connector_union)
                else:
                    union, connector_union = cached_after
        else:
            union, connector_union = cached

        pts = division_points_np[b_idx]  # [G*T*3, 2]

        def _majority_off(target_union):
            inside = shapely.contains_xy(target_union, pts[:, 0], pts[:, 1])
            off = (~inside).reshape(G, T, 3)
            return torch.from_numpy((off.sum(axis=-1) >= majority_k).ravel())

        off_mask = _majority_off(union) if union is not None else None
        connector_mask = _majority_off(connector_union) if connector_union is not None else None

        return off_mask, connector_mask

    # -------- ThreadPool run threads --------------------
    max_workers = min(os.cpu_count() or 1, 32)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_process_one, range(B)))  # order preserved

    # -------- write back to GPU ------------------------------
    for b_idx, masks in enumerate(results):
        if masks is None:
            continue  # already all-True

        off_mask, connector_mask = masks
        if off_mask is not None:
            off_road_matrix[b_idx].view(-1).copy_(
                off_mask.to(device, non_blocking=True)
            )

        if connector_mask is not None:
            off_lane_connector_matrix[b_idx].view(-1).copy_(
                connector_mask.to(device, non_blocking=True)
            )

    return off_road_matrix, off_lane_connector_matrix  # [B, G, T]  True ⇔ off-road


def speed_scale_route_masks(
    batch_rollout,
    off_road_matrix: torch.BoolTensor,
    emergency_lane_matrix: torch.BoolTensor,
    *,
    v_ref: float = 8.0,
    alpha: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply speed-based scaling to off-road and emergency-lane masks.

    1) Normalize speed by v_ref into [0, 1].
    2) Amplify mask from 1 → 1+alpha (bounded).
    3) Only blend when all trajectories of a batch start as True at t=0; otherwise keep 0/1 (as float).
    """
    speed = batch_rollout["speed"]  # [B, G, T]

    norm_speed = torch.clamp(speed / max(v_ref, 1e-6), 0.0, 1.0)
    gain = 1.0 + alpha * norm_speed

    def _blend(mask_bool: torch.BoolTensor) -> torch.Tensor:
        mask_float = mask_bool.to(speed.dtype)
        # Only scale when each trajectory is True at t=0
        apply_scale = mask_bool[:, :, :1]  # [B,G,1]

        # Decay gain linearly based on when the mask first turns False to encourage early exit.
        t_len = mask_bool.shape[2]
        time_idx = torch.arange(t_len, device=mask_bool.device, dtype=torch.long)
        false_idx = torch.where(
            ~mask_bool,
            time_idx.view(1, 1, -1),
            torch.full(mask_bool.shape, t_len, device=mask_bool.device, dtype=torch.long),
        )
        first_false = false_idx.min(dim=2).values  # [B, G]

        # first_false = 0  → strongest decay; first_false = t_len (never False) → zero decay
        denom = max(t_len - 1, 1)
        decay = (1.0 - first_false.to(speed.dtype) / denom).clamp(min=0.0, max=1.0).unsqueeze(-1)  # [B, G, 1]
        gain_scaled = gain - alpha * decay
        blended = mask_float * gain_scaled
        return torch.where(apply_scale, blended, mask_float)

    off_road_scaled = _blend(off_road_matrix)
    emergency_scaled = _blend(emergency_lane_matrix)

    return off_road_scaled, emergency_scaled


def get_route_geometry_matrix(
    batch_data,
    batch_rollout,
    lateral_dist
) -> tuple[torch.Tensor, torch.BoolTensor, torch.Tensor, torch.Tensor]:
    # Reuse polygon masks to know if the ego is inside drivable area / connectors
    off_road_matrix, off_lane_connector_matrix = get_road_matrix(
        batch_data,
        batch_rollout
    )  # [B, G, T], [B, G, T]

    on_lane_connector_matrix = (~off_road_matrix) & (~off_lane_connector_matrix)  # [B, G, T]

    center_dev_ratio_matrix, opposite_lane_matrix, emergency_lane_matrix = get_center_deviation_matrix(
        batch_data,
        batch_rollout,
        off_road_matrix,  # [B, G, T]
        off_lane_connector_matrix,  # [B, G, T],
        lateral_dist
    )  # [B, G, T], [B, G, T]
    
    off_road_matrix, emergency_lane_matrix = speed_scale_route_masks(
        batch_rollout,
        off_road_matrix,
        emergency_lane_matrix,
    )

    return center_dev_ratio_matrix, opposite_lane_matrix, emergency_lane_matrix, off_road_matrix, on_lane_connector_matrix