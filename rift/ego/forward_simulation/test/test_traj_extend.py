#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Minimal visual sanity test for traj_extend.

Run from repo root:

    python rift/ego/forward_simulation/test/test_traj_extend.py

Creates an image under rift/ego/forward_simulation/test/images.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-friendly
import matplotlib.pyplot as plt
import torch

from rift.ego.forward_simulation.utils.traj_utils import traj_extend


def _make_sample_trajs(dt: float, T: int = 5) -> torch.Tensor:
    """Fabricate a batch of toy trajectories for visualization."""
    t = torch.arange(1, T + 1, dtype=torch.float32) * dt

    straight = torch.stack((0.8 * t, torch.zeros_like(t)), dim=-1)
    left_turn = torch.stack((1.2 * torch.sin(t) + 1.5, 1.2 * (1 - torch.cos(t))), dim=-1)
    accelerating = torch.stack((0.35 * t * t, -0.2 * t), dim=-1)

    traj = torch.stack((straight, left_turn, accelerating), dim=0)  # [G,T,2]
    return traj.unsqueeze(0)  # [B=1,G,T,2]


def _plot(traj: torch.Tensor, extended: torch.Tensor, out_path: Path, dt: float) -> None:
    """Plot original vs extended portions for each group."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base = traj[0].cpu().numpy()
    ext = extended[0].cpu().numpy()
    T = base.shape[1]
    out_T = ext.shape[1]

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(10, 4))
    for g in range(base.shape[0]):
        orig_xy = base[g]
        ext_xy = ext[g]
        ax.plot(ext_xy[:, 0], ext_xy[:, 1], color=colors[g], linewidth=2.0, label=f"group {g} (extended)")
        ax.scatter(orig_xy[:, 0], orig_xy[:, 1], color=colors[g], edgecolor="white", zorder=3, s=50, label=f"group {g} known")
        ax.plot(
            [orig_xy[-1, 0], ext_xy[-1, 0]],
            [orig_xy[-1, 1], ext_xy[-1, 1]],
            color=colors[g],
            linestyle=":",
            linewidth=1.2,
        )

    ax.set_title(f"traj_extend demo (dt={dt}, T={T} -> out_T={out_T})")
    ax.axis("equal")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", ncol=2, fontsize="small")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual test for traj_extend")
    parser.add_argument("--dt", type=float, default=0.5, help="Timestep in seconds")
    parser.add_argument("--out-T", type=int, default=12, dest="out_T", help="Output horizon")
    parser.add_argument(
        "--out-path",
        type=Path,
        default=Path(__file__).resolve().parent / "images" / "traj_extend_demo.png",
        help="Where to save the plot",
    )
    args = parser.parse_args()

    torch.manual_seed(0)
    traj = _make_sample_trajs(dt=args.dt)
    extended = traj_extend(traj, dt=args.dt, out_T=args.out_T)

    assert extended.shape[2] == args.out_T, "Extended trajectory has unexpected length"
    assert extended.shape[:3] == (traj.shape[0], traj.shape[1], args.out_T), "Batch/group dimensions changed"

    _plot(traj, extended, args.out_path, dt=args.dt)
    print(f"Saved visualization to {args.out_path}")


if __name__ == "__main__":
    main()
