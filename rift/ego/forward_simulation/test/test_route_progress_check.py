#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Numerical and visual tests for get_delta_progress_matrix."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from rift.ego.forward_simulation.traj_eval.route_progress_check import (
    get_delta_progress_matrix,
)


def _build_routes(r_len: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct two batched routes with padding and masks."""
    # Route 0: straight line along x from 0 to 30 (11 points)
    route0_xy = torch.stack(
        (torch.linspace(0.0, 30.0, 11), torch.zeros(11)), dim=-1
    )
    route0_yaw = torch.zeros(len(route0_xy))

    # Route 1: L-shape (x then +y), 7 points each segment
    x_part = torch.stack((torch.linspace(0.0, 14.0, 7), torch.zeros(7)), dim=-1)
    y_part = torch.stack(
        (torch.full((7,), 14.0), torch.linspace(2.0, 14.0, 7)), dim=-1
    )
    route1_xy = torch.cat((x_part, y_part), dim=0)
    # Yaw approximations: 0 rad on x part, pi/2 on y part
    route1_yaw = torch.cat(
        (torch.zeros(len(x_part)), torch.full((len(y_part),), torch.pi / 2)), dim=0
    )

    # Pad to r_len
    pad0 = r_len - route0_xy.shape[0]
    pad1 = r_len - route1_xy.shape[0]
    route0 = torch.cat(
        (
            route0_xy,
            torch.zeros((pad0, 2)),
        ),
        dim=0,
    )
    route1 = torch.cat(
        (
            route1_xy,
            torch.zeros((pad1, 2)),
        ),
        dim=0,
    )
    yaw0 = torch.cat((route0_yaw, torch.zeros(pad0)))
    yaw1 = torch.cat((route1_yaw, torch.zeros(pad1)))

    global_route = torch.stack(
        (
            torch.cat((route0, yaw0.unsqueeze(-1)), dim=-1),
            torch.cat((route1, yaw1.unsqueeze(-1)), dim=-1),
        ),
        dim=0,
    )

    mask0 = torch.zeros(r_len, dtype=torch.bool)
    mask0[: route0_xy.shape[0]] = True
    mask1 = torch.zeros(r_len, dtype=torch.bool)
    mask1[: route1_xy.shape[0]] = True
    ref_mask = torch.stack((mask0, mask1), dim=0)
    return global_route, ref_mask


def _build_rollouts(global_route: torch.Tensor) -> torch.Tensor:
    """Create rollout centers that follow each route with small noise."""
    B = global_route.shape[0]
    G = 2
    T = 20
    rollout = torch.zeros((B, G, T, 2))

    # Batch 0: straight along x with slight lateral noise
    x_vals = torch.linspace(-2.0, 32.0, T)
    rollout[0, 0, :, 0] = x_vals
    rollout[0, 0, :, 1] = 0.2 * torch.sin(torch.linspace(0, 3.14, T))
    rollout[0, 1, :, 0] = x_vals + 1.0  # slight lead
    rollout[0, 1, :, 1] = -0.2 * torch.cos(torch.linspace(0, 3.14, T))

    # Batch 1: follow L with corner cut then recover
    # First half along x, second half turning upward
    x_vals = torch.linspace(-1.0, 16.0, T)
    y_vals = torch.cat((torch.zeros(T // 2), torch.linspace(0.0, 15.0, T - T // 2)))
    rollout[1, 0, :, 0] = x_vals
    rollout[1, 0, :, 1] = y_vals + 0.5 * torch.sin(torch.linspace(0, 3.14, T))
    rollout[1, 1, :, 0] = x_vals + 0.5
    rollout[1, 1, :, 1] = y_vals - 0.5

    return rollout


def _build_heading_speed(rollout: torch.Tensor, dt: float=0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiate rollout to produce heading (rad) and speed (m/s)."""
    delta = torch.zeros_like(rollout)
    delta[..., 1:, :] = rollout[..., 1:, :] - rollout[..., :-1, :]
    delta[..., 0, :] = delta[..., 1, :]
    heading = torch.atan2(delta[..., 1], delta[..., 0])
    speed = torch.linalg.norm(delta, dim=-1) / dt
    # Repeat last value so the final step is not zeroed
    heading[..., -1] = heading[..., -2]
    speed[..., -1] = speed[..., -2]
    return heading, speed


def _route_length(global_route: torch.Tensor, ref_mask: torch.Tensor) -> torch.Tensor:
    valid_pts = global_route[..., :2]
    masked = valid_pts * ref_mask.unsqueeze(-1)
    delta = masked[:, 1:, :] - masked[:, :-1, :]
    seg_len = torch.linalg.norm(delta, dim=-1) * (ref_mask[:, 1:] & ref_mask[:, :-1])
    return seg_len.sum(dim=-1)


def _assert_monotonic(delta_progress: torch.Tensor) -> None:
    if not torch.all(delta_progress >= -1e-4):
        raise AssertionError("Progress is not monotonic along time for a rollout.")


def _assert_delta_consistency(progress: torch.Tensor, delta_progress: torch.Tensor, lateral: torch.Tensor, heading_diff: torch.Tensor, route_len: torch.Tensor) -> None:
    diff = torch.zeros_like(progress)
    diff[..., 1:] = progress[..., 1:] - progress[..., :-1]

    # Only enforce consistency when inside route (not clamped) and roughly aligned
    interior = (progress > 1.0) & (progress < (route_len[:, None, None] - 1e-6))
    well_aligned = (lateral.abs() < 2.5) & (heading_diff.abs() < 0.4)
    mask = interior & well_aligned

    if mask.any():
        if not torch.allclose(diff[mask], delta_progress[mask], atol=0.25, rtol=1e-3):
            raise AssertionError("delta_progress does not match finite differences of progress in aligned interior steps.")


def _assert_padding_respected(progress: torch.Tensor, route_len: torch.Tensor) -> None:
    # Ensure max progress is bounded by total route length
    max_progress = progress.max(dim=-1).values  # [B, G]
    upper = route_len.unsqueeze(1) + 0.5
    if not torch.all(max_progress <= upper):
        raise AssertionError("Padded route tail appears to affect progress bounds.")


def _assert_straight_route_accuracy(progress: torch.Tensor, rollout: torch.Tensor) -> None:
    # For batch 0 route length 30, progress should match x-position clamp
    x = rollout[0, 0, :, 0].clamp(min=0.0, max=30.0)
    expected = x
    if not torch.allclose(progress[0, 0], expected, atol=0.05, rtol=1e-3):
        raise AssertionError("Straight-route progress deviates from analytical expectation.")


def _assert_lateral_and_heading(lateral: torch.Tensor, heading_diff: torch.Tensor, rollout: torch.Tensor) -> None:
    # On straight segment, lateral distance should match y offset sign
    y = rollout[0, 0, :-1, 1]
    if not torch.allclose(lateral[0, 0, :-1], y, atol=0.2, rtol=1e-3):
        raise AssertionError("Lateral distance on straight route mismatches y offset.")

    if not torch.all(torch.abs(heading_diff[0, 0]) < 0.2):
        raise AssertionError("Heading difference exceeds tolerance on aligned rollouts.")


def _plot_example(global_route: torch.Tensor, ref_mask: torch.Tensor, rollout: torch.Tensor, progress: torch.Tensor, lateral: torch.Tensor, heading_diff: torch.Tensor, output_dir: Path, plot_batch: int = 0, plot_group: int = 0) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = plt.cm.get_cmap("viridis")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax_xy, ax_prog, ax_lat = axes

    # Plot selected batch/route
    valid = ref_mask[plot_batch]
    route_sel = global_route[plot_batch, valid, :2]
    ax_xy.plot(route_sel[:, 0], route_sel[:, 1], "k--", linewidth=1.5, label=f"Route {plot_batch}")

    # Plot rollout for selected batch/group colored by progress
    vals = progress[plot_batch, plot_group].numpy()
    pts = rollout[plot_batch, plot_group].numpy()
    sc = ax_xy.scatter(pts[:, 0], pts[:, 1], c=vals, cmap=colors, s=30, label=f"Rollout {plot_batch}-{plot_group}")
    plt.colorbar(sc, ax=ax_xy, label="Progress (m)")
    # Set symmetric padded bounds to avoid compressed y ticks
    all_pts = torch.cat((route_sel, torch.as_tensor(pts), rollout[plot_batch, 1 - plot_group]), dim=0)
    xy_min = all_pts.min(dim=0).values
    xy_max = all_pts.max(dim=0).values
    span = (xy_max - xy_min).clamp(min=1.0)
    pad = 0.15 * span
    xlim = (xy_min[0] - pad[0], xy_max[0] + pad[0])
    ylim = (xy_min[1] - pad[1], xy_max[1] + pad[1])

    ax_xy.set_xlim(*xlim)
    ax_xy.set_ylim(*ylim)
    ax_xy.set_xlabel("X (m)")
    ax_xy.set_ylabel("Y (m)")
    ax_xy.set_title(f"Route vs. rollout (batch {plot_batch})")
    ax_xy.grid(True, linestyle=":", alpha=0.4)
    ax_xy.legend()

    # Progress over time for the same batch/group
    t = torch.arange(progress.shape[-1])
    delta = torch.zeros_like(progress[plot_batch, plot_group])
    delta[1:] = torch.diff(progress[plot_batch, plot_group])
    prog_line, = ax_prog.plot(t, progress[plot_batch, plot_group].numpy(), label="progress (m)", color="C0")
    ax_prog.set_xlabel("Step")
    ax_prog.set_ylabel("Progress (m)", color="C0")
    ax_prog.tick_params(axis="y", labelcolor="C0")

    ax_prog2 = ax_prog.twinx()
    delta_line, = ax_prog2.plot(t, delta.numpy(), label="delta_progress (m)", color="C1", linestyle="--")
    ax_prog2.set_ylabel("Delta progress (m)", color="C1")
    ax_prog2.tick_params(axis="y", labelcolor="C1")

    ax_prog.set_title(f"Progress and delta (batch {plot_batch}, group {plot_group})")
    ax_prog.grid(True, linestyle=":", alpha=0.4)
    ax_prog.legend([prog_line, delta_line], ["progress", "delta_progress"], loc="best")

    # Lateral and heading deviation for the same batch/group
    ax_lat.plot(t, lateral[plot_batch, plot_group].numpy(), label="lateral (m)", color="C2")
    ax_lat2 = ax_lat.twinx()
    ax_lat2.plot(t, heading_diff[plot_batch, plot_group].numpy(), label="heading diff (rad)", color="C3", linestyle="--")
    ax_lat.set_xlabel("Step")
    ax_lat.set_ylabel("Lateral distance (m)", color="C2")
    ax_lat2.set_ylabel("Heading diff (rad)", color="C3")
    ax_lat.tick_params(axis="y", labelcolor="C2")
    ax_lat2.tick_params(axis="y", labelcolor="C3")
    ax_lat.set_title(f"Lateral offset and heading error (batch {plot_batch}, group {plot_group})")
    ax_lat.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    out_path = output_dir / "route_progress_demo.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def run_tests(save_dir: str = "images") -> None:
    global_route, ref_mask = _build_routes()
    rollout = _build_rollouts(global_route)
    heading, speed = _build_heading_speed(rollout)

    batch_data = {"global_route": global_route}
    batch_mask = {"global_route": ref_mask}
    batch_rollout = {"center": rollout, "heading": heading, "speed": speed}

    progress, delta_progress, lateral, heading_diff = get_delta_progress_matrix(batch_data, batch_mask, batch_rollout)

    route_len = _route_length(global_route, ref_mask)
    _assert_monotonic(delta_progress)
    _assert_delta_consistency(progress, delta_progress, lateral, heading_diff, route_len)
    _assert_padding_respected(progress, route_len)
    _assert_straight_route_accuracy(progress, rollout)
    _assert_lateral_and_heading(lateral, heading_diff, rollout)

    out_path = _plot_example(global_route, ref_mask, rollout, progress, lateral, heading_diff, Path(__file__).parent / save_dir, plot_batch=0, plot_group=0)
    print("[OK] Numerical checks passed.")
    print(f"[OK] Visualization saved to {out_path.resolve()}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Test get_delta_progress_matrix with synthetic cases")
    parser.add_argument("--save-dir", type=str, default="images", help="Where to save visualization under test directory")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    run_tests(save_dir=args.save_dir)


if __name__ == "__main__":
    main()
