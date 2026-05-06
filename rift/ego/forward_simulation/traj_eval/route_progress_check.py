import math
import torch


def get_delta_progress_matrix(
    batch_data,
    batch_mask,
    batch_rollout,
    dt=0.1,
    chunk_size: int = 400,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute per-point progress on the global route and the per-step delta progress.

    Returns:
        progress: [B, G, T] arc-length along route, clamped to [0, route_length]
        delta_progress: [B, G, T] per-step progress from velocity projection (meters/step)
        lateral_dist: [B, G, T] absolute lateral offset (perpendicular component to chosen seg direction)
        heading_diff: [B, G, T] absolute heading difference to chosen seg direction in [0, pi]
    """
    center = batch_rollout["center"]               # [B, G, T, 2]
    heading = batch_rollout["heading"]             # [B, G, T]
    speed = batch_rollout["speed"]                 # [B, G, T]
    vel = torch.stack((speed * torch.cos(heading), speed * torch.sin(heading)), dim=-1)  # [B, G, T, 2]

    route = batch_data["global_route"]             # [B, S+1, 3] (x, y, yaw)
    mask = batch_mask["global_route"]              # [B, S+1] bool

    device = route.device
    dtype = route.dtype

    route_pos = route[..., :2]                     # [B, S+1, 2]
    B_total, G, T, _ = center.shape
    S = route_pos.shape[1] - 1                     # num segments

    if S <= 0:
        zero = torch.zeros((B_total, G, T), device=device, dtype=dtype)
        return zero, zero, zero, zero

    # preallocate outputs
    progress = torch.zeros((B_total, G, T), device=device, dtype=dtype)
    delta_progress = torch.zeros_like(progress)
    lateral_dist = torch.zeros_like(progress)
    heading_diff = torch.zeros_like(progress)

    eps = 1e-6

    for start in range(0, B_total, chunk_size):
        end = min(start + chunk_size, B_total)
        sl = slice(start, end)

        center_chunk = center[sl]   # [B, G, T, 2]
        vel_chunk = vel[sl]         # [B, G, T, 2]
        heading_chunk = heading[sl] # [B, G, T]
        route_chunk = route_pos[sl] # [B, S+1, 2]
        mask_chunk = mask[sl]       # [B, S+1]

        B = center_chunk.shape[0]

        # valid segments
        seg_mask = mask_chunk[:, 1:] & mask_chunk[:, :-1]          # [B, S]
        p0 = route_chunk[:, :-1]                                   # [B, S, 2]
        p1 = route_chunk[:, 1:]                                    # [B, S, 2]
        seg = p1 - p0                                              # [B, S, 2]
        seg_len = torch.linalg.norm(seg, dim=-1)                   # [B, S]
        seg_len = torch.where(seg_mask, seg_len, torch.zeros_like(seg_len))
        seg_len_safe = seg_len.clamp(min=eps)

        seg_dir = seg / seg_len_safe.unsqueeze(-1)                 # [B, S, 2] (unit-ish)
        seg_dir = torch.where(seg_mask.unsqueeze(-1), seg_dir, torch.zeros_like(seg_dir))

        # cumdist at waypoint i (start of segment i is cumdist[..., i])
        cumdist = torch.zeros((B, S + 1), device=device, dtype=dtype)
        cumdist[:, 1:] = torch.cumsum(seg_len, dim=1)
        route_total_len = cumdist[:, -1]                            # [B]

        # ---------- project points to all segments (use CLAMPED projection for choosing nearest segment) ----------
        # p_rel: [B, G, T, S, 2]
        p_rel = center_chunk.unsqueeze(3) - p0[:, None, None, :, :]
        proj_s = (p_rel * seg_dir[:, None, None, :, :]).sum(-1)     # [B, G, T, S] (unclamped scalar along seg_dir)

        # clamped to segment for distance comparison (stable "closest segment" criterion)
        proj_s_clamped = proj_s.clamp(min=0.0)
        proj_s_clamped = torch.minimum(proj_s_clamped, seg_len[:, None, None, :])

        foot_clamped = p0[:, None, None, :, :] + seg_dir[:, None, None, :, :] * proj_s_clamped.unsqueeze(-1)
        resid_clamped = center_chunk.unsqueeze(3) - foot_clamped
        dist_sq = (resid_clamped * resid_clamped).sum(-1)           # [B, G, T, S]
        dist_sq = dist_sq.masked_fill(~seg_mask[:, None, None, :], float("inf"))

        min_dist_sq, min_idx = dist_sq.min(dim=-1)                  # [B, G, T], [B, G, T]

        # ---------- gather base (clamped) quantities on the chosen segment ----------
        seg_dir_exp = seg_dir[:, None, None, :, :].expand(B, G, T, S, 2)
        seg_dir_min = seg_dir_exp.gather(
            3, min_idx[..., None, None].expand(B, G, T, 1, 2)
        ).squeeze(3)                                                # [B, G, T, 2]

        cumstart = cumdist[:, :-1]                                  # [B, S]

        # ---------- detect endpoint extrapolation and FREEZE direction ----------
        # derive first/last valid segment indices to avoid zero-length directions
        # first valid
        first_valid = torch.argmax(seg_mask.float(), dim=1)                         # [B]
        # last valid: flip then argmax
        last_valid = (seg_mask.shape[1] - 1 - torch.argmax(torch.flip(seg_mask, [1]).float(), dim=1))

        first_idx = first_valid[:, None, None].expand(B, G, T)  # [B,G,T]
        last_idx  = last_valid[:,  None, None].expand(B, G, T)

        ar = torch.arange(B, device=device)

        # compute "beyond end" using last valid segment direction and endpoint
        p1_last = p1[ar, last_valid]                 # [B, 2]
        t_last  = seg_dir[ar, last_valid]            # [B, 2]
        extra_end = ((center_chunk - p1_last[:, None, None, :]) * t_last[:, None, None, :]).sum(-1)  # [B,G,T]
        beyond_end = extra_end > 0.0

        # compute "before start" using first valid segment direction and start point
        p0_first = p0[ar, first_valid]               # [B, 2]
        t_first  = seg_dir[ar, first_valid]          # [B, 2]
        extra_start = ((center_chunk - p0_first[:, None, None, :]) * t_first[:, None, None, :]).sum(-1)  # [B,G,T]
        before_start = extra_start < 0.0

        # override idx + direction for extrapolation zones
        idx_use = torch.where(beyond_end, last_idx, torch.where(before_start, first_idx, min_idx))
        # direction to use
        t_use = torch.where(
            beyond_end[..., None], t_last[:, None, None, :],
            torch.where(before_start[..., None], t_first[:, None, None, :], seg_dir_min)
        )

        # segment start points for idx_use (for building foot point on RAY)
        p0_exp = p0[:, None, None, :, :].expand(B, G, T, S, 2)
        p0_use = p0_exp.gather(3, idx_use[..., None, None].expand(B, G, T, 1, 2)).squeeze(3)  # [B,G,T,2]

        # cumstart for idx_use
        cumstart_exp = cumstart[:, None, None, :].expand(B, G, T, S)
        cumstart_use = cumstart_exp.gather(3, idx_use.unsqueeze(-1)).squeeze(-1)               # [B,G,T]

        # seg_len for idx_use
        seglen_exp = seg_len[:, None, None, :].expand(B, G, T, S)
        seglen_use = seglen_exp.gather(3, idx_use.unsqueeze(-1)).squeeze(-1)                   # [B,G,T]

        # scalar along the chosen direction ON THE RAY (no clamp for extrapolation)
        s_ray = ((center_chunk - p0_use) * t_use).sum(-1)                                       # [B,G,T]

        # build foot point on the RAY (not segment) and compute lateral as perpendicular component
        foot_ray = p0_use + t_use * s_ray.unsqueeze(-1)                                         # [B,G,T,2]
        r_perp = center_chunk - foot_ray                                                        # [B,G,T,2]

        # signed lateral distance: cross(t_hat, r_perp) since t_hat is unit => magnitude == lateral
        lateral = t_use[..., 0] * r_perp[..., 1] - t_use[..., 1] * r_perp[..., 0]               # [B,G,T]
        lateral_dist[sl] = lateral

        # progress: cumstart + s_ray, BUT for interior you may want clamp to [0, seg_len] to stay on segment
        # your requirement: allow extrapolation at both ends, but still "based on valid seg".
        # So: interior clamp, ends free.
        s_interior = s_ray.clamp(min=0.0)
        s_interior = torch.minimum(s_interior, seglen_use)

        s_use = torch.where((beyond_end | before_start), s_ray, s_interior)

        # clamp progress outside route to [0, route_total_len]
        progress_out = torch.where(
            before_start,
            torch.zeros_like(s_use),
            torch.where(beyond_end, route_total_len[:, None, None], cumstart_use + s_use),
        )
        progress[sl] = progress_out

        # heading diff w.r.t. chosen direction
        route_heading = torch.atan2(t_use[..., 1], t_use[..., 0])
        hd = (heading_chunk - route_heading + math.pi) % (2 * math.pi) - math.pi
        heading_diff[sl] = hd

        # delta progress via velocity projection onto chosen direction
        v_parallel = (vel_chunk * t_use).sum(-1)   # [B,G,T]
        v_parallel = v_parallel.clamp(min=0.0)     # no reward for reverse
        v_parallel = torch.where(beyond_end | before_start, torch.zeros_like(v_parallel), v_parallel)
        delta_progress[sl] = v_parallel * dt

    lateral_dist = lateral_dist.abs()  # take absolute value for reward/penalty calculation; sign is not needed downstream
    heading_diff = heading_diff.abs()  # take absolute value for reward/penalty calculation; sign is not needed downstream

    return progress, delta_progress, lateral_dist, heading_diff


def get_progress_matrix(lateral_dist, heading_diff, penalty_boundary=3.0, safe_threshold=0.2, max_heading_diff=torch.pi/3) -> torch.Tensor:
    """
    Compute global deviation ratio matrix from lateral distance matrix and heading deviation ratio matrix from heading diff matrix.

    Args:
        lateral_dist: [B, G, T] absolute lateral offset to route (meters)
        heading_diff: [B, G, T] absolute heading difference to route (radians)
    Returns:
        global_dev_ratio: [B, G, T] global deviation ratio (0-1)
        heading_dev_ratio: [B, G, T] heading deviation ratio (0-1)
    """
    global_dev_ratio = torch.clamp(
        (lateral_dist.abs() - safe_threshold) / max(penalty_boundary - safe_threshold, 1e-6),
        min=0.0,
        max=1.0
    )

    heading_dev_ratio = torch.clamp(
        (heading_diff.abs() / max_heading_diff),
        min=0.0,
        max=1.0
    )

    return global_dev_ratio, heading_dev_ratio