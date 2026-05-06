"""
Shape inflation utilities shared by forward simulation paradigms.

Values are aligned with PDM-Lite config defaults:
- Ego: extent_ego_bbs_speed_threshold=5 m/s, slow_speed_extent_factor_ego=1.0,
  high_speed_extent_factor_ego_x=1.3 (length), high_speed_extent_factor_ego_y=1.2 (width).
- Others: high_speed_min_extent_x_other_vehicle=1.2 → ramps to
  high_speed_extent_x_factor_other_vehicle=1.5 across the forecast horizon;
  high_speed_min_extent_y_other_vehicle=1.0 → ramps to
  high_speed_extent_y_factor_other_vehicle=1.3.
"""

from __future__ import annotations

import torch


def inflate_ego_shape_by_speed(
    base_shape: torch.Tensor,  # [..., 2] -> [width, length]
    speed: torch.Tensor,       # [..., Tr] or [...]
    speed_threshold: float = 5.0,
    slow_width_factor: float = 1.05,
    slow_length_factor: float = 1.2,
    fast_width_factor: float = 1.1,
    fast_length_factor: float = 1.3,
) -> torch.Tensor:
    """
    Inflate ego width/length based on speed, returning a time-aligned shape.

    Parameters mirror PDM-Lite defaults to stay consistent with autopilot sizing.

    Args:
        base_shape: [..., 2] width/length (time-invariant input shape).
        speed: [..., Tr] speeds used to pick slow/fast factors.
        speed_threshold: switch point between slow/fast inflation.
        slow_width_factor: width multiplier when below threshold.
        slow_length_factor: length multiplier when below threshold.
        fast_width_factor: width multiplier when above threshold.
        fast_length_factor: length multiplier when above threshold.

    Returns:
        [..., Tr, 2] inflated width/length per time step.
    """
    # Ensure speed has a time dimension for broadcasting.
    if speed.dim() == base_shape.dim():
        speed_time = speed
    else:
        speed_time = speed.unsqueeze(-1) if speed.dim() == base_shape.dim() - 1 else speed

    slow = speed_time < speed_time.new_tensor(speed_threshold)

    width_scale = torch.where(
        slow,
        speed_time.new_tensor(slow_width_factor),
        speed_time.new_tensor(fast_width_factor),
    )
    length_scale = torch.where(
        slow,
        speed_time.new_tensor(slow_length_factor),
        speed_time.new_tensor(fast_length_factor),
    )

    scale = torch.stack((width_scale, length_scale), dim=-1)  # [..., Tr, 2]
    return base_shape.unsqueeze(-2) * scale


def inflate_other_shapes_over_time(
    base_shape: torch.Tensor,  # [..., 2] -> [width, length]
    rollout_length: int,
    min_length_factor: float = 1.1,
    max_length_factor: float = 1.2,
    min_width_factor: float = 1.05,
    max_width_factor: float = 1.1,
) -> torch.Tensor:
    """
    Linearly inflate other vehicles' shapes over the forecast horizon.

    The default factors follow the PDM-Lite other-vehicle forecasting settings and
    spread the inflation across the virtual rollout length to reflect increasing
    uncertainty the further we predict.

    Args:
        base_shape: [..., 2] width/length (time-invariant input shape).
        rollout_length: number of rollout steps (Tr).
        min_length_factor: starting length multiplier.
        max_length_factor: ending length multiplier.
        min_width_factor: starting width multiplier.
        max_width_factor: ending width multiplier.

    Returns:
        [..., rollout_length, 2] inflated width/length per time step.
    """
    if rollout_length <= 1:
        scale = base_shape.new_tensor([[min_width_factor, min_length_factor]])
        return base_shape.unsqueeze(-2) * scale

    time_ratio = torch.linspace(
        0.0,
        1.0,
        steps=rollout_length,
        device=base_shape.device,
        dtype=base_shape.dtype,
    )  # [Tr]

    length_scale = min_length_factor + (max_length_factor - min_length_factor) * time_ratio
    width_scale = min_width_factor + (max_width_factor - min_width_factor) * time_ratio

    scale = torch.stack((width_scale, length_scale), dim=-1)  # [Tr, 2]
    return base_shape.unsqueeze(-2) * scale


def asymmetric_vertices_by_speed(
    center: torch.Tensor,   # [..., Tr, 2]
    heading: torch.Tensor,  # [..., Tr]
    speed: torch.Tensor,    # [..., Tr]
    base_shape: torch.Tensor,  # [..., 2] width, length (time-invariant)
    *,
    width_scale: float = 1.1,
    v_head_min: float = 2.0,
    v_head_max: float = 5.0,
    head_scale_min: float = 1.1,
    head_scale_max: float = 1.2,
    tail_scale: float = 1.2,
) -> torch.Tensor:
    """
    Build oriented box vertices with speed-dependent asymmetric length inflation.

    - Width is always scaled symmetrically by `width_scale` (default 1.1).
    - When speed ∈ [v_head_min, v_head_max], extra length (1.1→1.2 default) goes to the front.
    - When speed < v_head_min, length inflation (tail_scale, default 1.2) goes to the rear.

    Returns: vertices shape [..., Tr, 4, 2] ordered (FL, RL, RR, FR).
    """

    # Ensure base_shape has trailing width/length only
    width0 = base_shape[..., 0].unsqueeze(-1)  # [..., 1]
    length0 = base_shape[..., 1].unsqueeze(-1)

    # Symmetric width
    half_w = 0.5 * width0 * center.new_tensor(width_scale)  # [..., 1]
    half_w_t = half_w.expand_as(speed)  # [..., Tr]

    # Length scales by speed
    v_clamped = torch.clamp(speed, v_head_min, v_head_max)
    head_scale = center.new_tensor(head_scale_min) + (v_clamped - v_head_min) * (
        (head_scale_max - head_scale_min) / max(v_head_max - v_head_min, 1e-6)
    )
    length_scale = torch.where(speed >= v_head_min, head_scale, center.new_tensor(tail_scale))
    extra_len = (length_scale - 1.0) * length0  # [..., Tr]

    half_l = 0.5 * length0  # [..., 1]
    front_len = half_l + torch.where(speed >= v_head_min, extra_len, torch.zeros_like(extra_len))
    rear_len = half_l + torch.where(speed < v_head_min, extra_len, torch.zeros_like(extra_len))

    cos_h = torch.cos(heading).unsqueeze(-1)  # [..., Tr, 1]
    sin_h = torch.sin(heading).unsqueeze(-1)

    dx = torch.stack((front_len, -rear_len, -rear_len, front_len), dim=-1)  # [..., Tr, 4]
    dy = torch.stack((half_w_t, half_w_t, -half_w_t, -half_w_t), dim=-1)

    x_world = dx * cos_h - dy * sin_h
    y_world = dx * sin_h + dy * cos_h

    return torch.stack((x_world, y_world), dim=-1) + center.unsqueeze(-2)