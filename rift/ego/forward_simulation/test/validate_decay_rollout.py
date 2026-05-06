#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from shapely.geometry import Polygon

from nuplan_plugin.maps.maps_datatypes import SemanticMapLayer
from rift.ego.forward_simulation.other_agents_rollout.decay_rollout import DecayPropagateRollout
from rift.ego.forward_simulation.utils.adv_utils import OTHERS_IDX


def build_synthetic_batch(rollout_length: int):
    B, N, G = 1, 6, 1
    C = 8
    dtype = torch.float32

    states = torch.zeros((B, N, C), dtype=dtype)
    x = torch.tensor([5.0, -15.0, -8.0, 8.0, -12.0, 3.0], dtype=dtype)
    y = torch.tensor([0.0, 10.0, 0.0, -1.0, -10.0, 1.0], dtype=dtype)
    h = torch.zeros(N, dtype=dtype)
    spd = torch.tensor([6.0, 6.0, 6.0, 3.0, 5.5, 8.0], dtype=dtype)

    states[0, :, OTHERS_IDX["x"]] = x
    states[0, :, OTHERS_IDX["y"]] = y
    states[0, :, OTHERS_IDX["h"]] = h
    states[0, :, OTHERS_IDX["vx"]] = spd
    states[0, :, OTHERS_IDX["vy"]] = 0.0
    states[0, :, OTHERS_IDX["speed"]] = spd
    states[0, :, OTHERS_IDX["width"]] = 2.0
    states[0, :, OTHERS_IDX["length"]] = 4.5

    actions = torch.zeros((B, N, 3), dtype=dtype)
    actions[0, :, 0] = 0.8
    actions[0, :, 1] = 0.02
    actions[0, 4, 1] = 0.15
    actions[0, :, 2] = 0.0

    connector_poly = Polygon([(0.0, -3.0), (50.0, -3.0), (50.0, 3.0), (0.0, 3.0)])
    map_polys = [{"connector_token": {"polygon": connector_poly, "type": SemanticMapLayer.LANE_CONNECTOR}}]
    traj = torch.zeros((B, G, rollout_length, 2), dtype=dtype)

    batch_data = {
        "others_states": states,
        "others_act": actions,
        "map_polys": map_polys,
        "traj": traj,
    }
    return batch_data, {}, connector_poly


def run_validation(out_dir: Path) -> int:
    rollout_length = 40
    dt = 0.1
    constant_frames = 6

    model = DecayPropagateRollout(
        rollout_length=rollout_length,
        infer_interval=1,
        virtual_time_step=dt,
        constant_frames=constant_frames,
    )

    batch_data, batch_mask, connector_poly = build_synthetic_batch(rollout_length)
    out = model.batch_others_rollout(batch_data, batch_mask)

    rollout = out["others_rollout"][0, 0]  # [N, T, 5]
    speed = torch.linalg.norm(rollout[..., 3:5], dim=-1)
    pos = rollout[..., :2]

    failures = []

    def assert_true(cond: bool, msg: str):
        if not cond:
            failures.append(msg)

    decision = min(constant_frames, rollout_length - 1)
    post_total = rollout_length - 1 - decision
    conn_ramp = max(int(np.ceil(post_total * 0.2)), 1) if post_total > 0 else 0
    off_ramp = max(int(np.ceil(post_total * 0.8)), 1) if post_total > 0 else 0

    pre_delta = speed[:, decision] - speed[:, 0]
    assert_true(bool((pre_delta >= -1e-4).all().item()), "pre-decision phase should keep constant action (no speed drop)")

    on_decision = (
        (pos[:, decision, 0] >= 0.0)
        & (pos[:, decision, 0] <= 50.0)
        & (pos[:, decision, 1] >= -3.0)
        & (pos[:, decision, 1] <= 3.0)
    )
    expected_on = torch.tensor([True, False, False, True, False, True])
    assert_true(bool((on_decision == expected_on).all().item()), "decision-frame connector classification mismatch")

    check_t = min(decision + max(conn_ramp, 1), rollout_length - 1)
    drop_conn0 = float(speed[0, decision] - speed[0, check_t])
    drop_conn5 = float(speed[5, decision] - speed[5, check_t])
    drop_off1 = float(speed[1, decision] - speed[1, check_t])
    assert_true(drop_conn0 > drop_off1 + 0.5, "connector vehicle should brake faster than off-connector")
    assert_true(drop_conn5 > drop_off1 + 0.5, "high-speed connector vehicle should brake faster than off-connector")

    enter_later = (
        (pos[2, :, 0] >= 0.0)
        & (pos[2, :, 0] <= 50.0)
        & (pos[2, :, 1] >= -3.0)
        & (pos[2, :, 1] <= 3.0)
    )
    if bool(enter_later.any().item()):
        entry_idx = int(torch.argmax(enter_later.to(torch.long)).item())
        assert_true(entry_idx > decision, "agent2 should enter connector after decision")
    assert_true(bool(torch.allclose(speed[1, decision + 1 :], speed[2, decision + 1 :], atol=0.35)), "off-connector post schedule should be consistent")

    assert_true(float(speed[:, -1].max()) < 1.5, "all agents should slow down significantly by rollout end")

    out_dir.mkdir(parents=True, exist_ok=True)

    speed_png = out_dir / "decay_rollout_speed_profiles.png"
    traj_png = out_dir / "decay_rollout_trajectories.png"

    t = np.arange(rollout_length, dtype=np.float32) * dt
    plt.figure(figsize=(12, 6))
    for i in range(speed.shape[0]):
        plt.plot(t, speed[i].cpu().numpy(), label=f"agent{i}")
    plt.axvline(t[decision], color="gray", linestyle=":", linewidth=1.2, label="decision frame")
    plt.title("Decay rollout speed profiles (new logic)")
    plt.xlabel("time [s]")
    plt.ylabel("speed [m/s]")
    plt.grid(True, alpha=0.25)
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(speed_png, dpi=180)
    plt.close()

    plt.figure(figsize=(8, 8))
    cx, cy = connector_poly.exterior.xy
    plt.fill(cx, cy, color="lightcyan", alpha=0.6, label="lane connector")
    for i in range(pos.shape[0]):
        plt.plot(pos[i, :, 0].cpu().numpy(), pos[i, :, 1].cpu().numpy(), label=f"agent{i}")
        plt.scatter(float(pos[i, 0, 0]), float(pos[i, 0, 1]), s=16)
    plt.axis("equal")
    plt.title("Decay rollout trajectories (new logic)")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.grid(True, alpha=0.25)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(traj_png, dpi=180)
    plt.close()

    report = {
        "pass": len(failures) == 0,
        "speed_png": str(speed_png),
        "traj_png": str(traj_png),
        "decision": decision,
        "conn_ramp": conn_ramp,
        "off_ramp": off_ramp,
    }
    report_path = out_dir / "decay_rollout_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if failures:
        print("[FAIL] Decay rollout validation failed:")
        for f in failures:
            print(f" - {f}")
    else:
        print("[PASS] Decay rollout validation passed.")
    print(f"Saved report: {report_path}")
    print(f"Saved figure: {speed_png}")
    print(f"Saved figure: {traj_png}")
    return 0 if not failures else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("rift/ego/forward_simulation/test/images"))
    args = parser.parse_args()
    raise SystemExit(run_validation(args.out_dir))


if __name__ == "__main__":
    main()
