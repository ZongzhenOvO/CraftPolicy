#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visualize group return, normalized advantage, and teacher labels from a rollout snapshot.

This script mirrors the CLI of test_forward_sim but focuses purely on scalar bars:
- Raw group returns from forward simulation.
- Robustly normalized group advantage from TrajEvaluator.get_group_advantage.
- Teacher label probabilities built the same way as Soft Align (softmax over advantage).
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from typing import Dict, Sequence, Tuple

import matplotlib

from rift.ego.fine_tuner.loss_utils import regret_temp_scale

matplotlib.use("Agg")  # headless-friendly backend
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from rift.ego.forward_simulation.traj_eval.traj_evaluator import TrajEvaluator
from rift.gym_carla.buffer.ego_rollout_buffer import (
    EgoRolloutBuffer,
    FrozenEgoRolloutBuffer,
)


# -------------------------
# Snapshot and buffer utils
# -------------------------

def _resolve_snapshot_path(path_like: str, index: int = 0) -> Path:
    path = Path(path_like)
    if path.is_dir():
        candidates = sorted(path.glob("*.pkl"))
        if not candidates:
            candidates = sorted(path.glob("*.pkl.used"))
        if not candidates:
            raise FileNotFoundError(f"No snapshot found under {path}")
        if not (-len(candidates) <= index < len(candidates)):
            raise IndexError(
                f"snapshot-index {index} out of range for {len(candidates)} candidates under {path}"
            )
        path = candidates[index]

    while path.suffix == ".used":
        path = path.with_suffix("")

    if path.suffix != ".pkl":
        raise ValueError(f"Snapshot must be a .pkl file, got {path}")

    if not path.exists():
        raise FileNotFoundError(f"Snapshot {path} does not exist")

    return path


def _load_ego_config(
    config_path: Path,
    route_name: str,
    ego_fine_tuner: str,
    cbv_policy: str,
    seed: int,
    buffer_capacity: int,
    train_repetitions: int = 1,
) -> Dict:
    cfg = OmegaConf.load(config_path)
    cfg = OmegaConf.to_container(cfg, resolve=True)
    cfg.setdefault("ego_fine_tuner", ego_fine_tuner)
    cfg.setdefault("cbv_policy_name", cbv_policy)
    cfg.setdefault("seed", seed)
    cfg["ego_fine_tuner"] = ego_fine_tuner
    cfg["cbv_policy_name"] = cbv_policy
    cfg["route_name"] = route_name
    cfg["train_repetitions"] = train_repetitions
    cfg["seed"] = seed
    cfg["buffer_capacity"] = buffer_capacity
    if "data_keys" not in cfg or not cfg["data_keys"]:
        raise KeyError("ego config must define data_keys")
    return cfg


def _restore_buffer(frozen: FrozenEgoRolloutBuffer, ego_config: Dict) -> EgoRolloutBuffer:
    buffer = EgoRolloutBuffer(mode="analysis", ego_config=ego_config)
    buffer.buffer_capacity = max(frozen.buffer_capacity, frozen.buffer_pos)
    buffer.buffer_pos = frozen.buffer_pos
    buffer.buffer_full = frozen.buffer_full
    buffer.buffer_data = {
        key: deque(data)
        for key, data in frozen.buffer_data.items()
    }
    return buffer


# -------------------------
# Core computation helpers
# -------------------------

@torch.inference_mode()
def _compute_returns_and_advantage(
    traj_eval: TrajEvaluator,
    ego_status: Dict,
    adv_info: Dict,
    device: torch.device,
    max_bg_per_chunk: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run forward simulation to get group returns and advantages for a single sample."""
    result = traj_eval.get_group_advantage(
        batch_ego_status=[ego_status],
        batch_trajectories=[adv_info["trajectories"]],
        batch_logits=[adv_info["logits"]],
        batch_global_route=[adv_info["global_route"]],
        batch_ego_state=[adv_info["ego_state"]],
        batch_others_states=[adv_info["others_states"]],
        batch_others_actions=[adv_info["others_actions"]],
        batch_map_polygons=[adv_info["map_polygons"]],
        device=device,
        max_bg_per_chunk=max_bg_per_chunk,
    )

    returns = result["ego_group_return"][0]  # shape: (valid_G,)
    valid_mask = result["ego_group_valid_mask"][0].bool()  # shape: (valid_G,)
    advantage = result["ego_group_advantage"][0]  # shape: (valid_G,)

    return returns, advantage, valid_mask


def _build_teacher_label(advantage: torch.Tensor, valid_mask: torch.Tensor, temperature: float, top_k: int = None) -> torch.Tensor:
    """Mimic soft_align_trainer: softmax over masked advantage to form teacher labels."""
    neg_inf = advantage.new_full((), -1e9)
    masked_adv = advantage.masked_fill(~valid_mask, neg_inf)
    if top_k and top_k > 0:
        k = min(int(top_k), masked_adv.numel())
        top_idx = torch.topk(masked_adv, k=k, dim=0).indices  # [k]

        keep = torch.zeros_like(valid_mask, dtype=torch.bool)
        keep[top_idx] = True
        keep = keep & valid_mask

        masked_adv = masked_adv.masked_fill(~keep, neg_inf)

        if keep.sum() == 0:
            return advantage.new_zeros(advantage.shape)
    
    teacher_probs = F.softmax(masked_adv / temperature, dim=0)
    teacher_probs = teacher_probs.masked_fill(~valid_mask, 0.0)
    return teacher_probs


def _even_sample_indices(total: int, limit: int) -> np.ndarray:
    limit = max(1, limit)
    if total <= limit:
        return np.arange(total)
    else:
        return np.linspace(0, total - 1, num=limit, endpoint=False, dtype=int)


def _plot_bars(
    returns: np.ndarray,
    advantage: np.ndarray,
    teacher_probs: np.ndarray,
    group_prob: np.ndarray,
    output_dir: Path,
    tracker_name: str,
    scenario_index: int,
    snapshot_index: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    group_num = returns.shape[0]
    colors = matplotlib.colormaps.get_cmap("tab20")
    bar_colors = [colors(i % 20) for i in range(group_num)]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), constrained_layout=True)

    axes[0].bar(np.arange(group_num), returns, color=bar_colors)
    axes[0].set_title("Group return")
    axes[0].set_xlabel("Group")
    axes[0].set_ylabel("Return")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.35)

    axes[1].bar(np.arange(group_num), advantage, color=bar_colors)
    axes[1].set_title("Normalized advantage")
    axes[1].set_xlabel("Group")
    axes[1].set_ylabel("Advantage")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.35)

    axes[2].bar(np.arange(group_num), teacher_probs, color=bar_colors)
    axes[2].set_title("Teacher label (softmax)")
    axes[2].set_xlabel("Group")
    axes[2].set_ylabel("Probability")
    axes[2].set_ylim(0.0, teacher_probs.max().item() if teacher_probs.size else 1.0)
    axes[2].grid(True, axis="y", linestyle=":", alpha=0.35)

    axes[3].bar(np.arange(group_num), group_prob, color=bar_colors)
    axes[3].set_title("Action prob (softmax logits)")
    axes[3].set_xlabel("Group")
    axes[3].set_ylabel("Probability")
    axes[3].set_ylim(0.0, group_prob.max().item() if group_prob.size else 1.0)
    axes[3].grid(True, axis="y", linestyle=":", alpha=0.35)

    fig.suptitle(f"{tracker_name} — scenario #{scenario_index} (snapshot #{snapshot_index})")
    out_path = output_dir / f"forward_group_adv_{scenario_index}_{snapshot_index}.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved visualization to {out_path.resolve()}")


# -------------------------
# Runner
# -------------------------

def run(args: argparse.Namespace) -> None:
    snapshot_path = _resolve_snapshot_path(args.snapshot, args.snapshot_index)
    frozen = FrozenEgoRolloutBuffer.from_disk(snapshot_path.as_posix())
    ego_config = _load_ego_config(
        Path(args.ego_config),
        route_name=args.route_name,
        ego_fine_tuner=args.ego_fine_tuner,
        cbv_policy=args.cbv_policy_name,
        seed=args.seed,
        buffer_capacity=frozen.buffer_capacity,
    )
    buffer = _restore_buffer(frozen, ego_config)

    data_cfg = OmegaConf.load(args.datamodule_config)
    if "fwd_sim" not in data_cfg:
        raise KeyError("datamodule config must define fwd_sim block")

    traj_eval = TrajEvaluator(data_cfg.fwd_sim)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    observations = list(buffer.get_key_data("ego_obs"))
    if not observations:
        raise RuntimeError("Buffer is empty; cannot run visualization")
    if args.scenario_index >= len(observations):
        raise IndexError(f"scenario_index {args.scenario_index} exceeds buffer length {len(observations)}")

    obs = observations[args.scenario_index]
    adv_info = obs["adv_info"]
    ego_status = obs["ego_status"]
    group_logits = adv_info["logits"]  # [G]

    returns_t, advantage_t, valid_mask = _compute_returns_and_advantage(
        traj_eval=traj_eval,
        ego_status=ego_status,
        adv_info=adv_info,
        device=device,
        max_bg_per_chunk=args.max_bg_per_chunk,
    )

    group_logits = regret_temp_scale(group_logits, advantage_t)

    teacher_probs_t = _build_teacher_label(
        advantage=advantage_t,
        valid_mask=valid_mask,
        temperature=args.teacher_temperature,
        top_k=args.top_k
    )

    group_log_prob = torch.log_softmax(group_logits / args.teacher_temperature, dim=0)  # [G]
    group_prob = torch.exp(group_log_prob)  # [G]
    entropy = - (group_prob * group_log_prob).sum().item()
    print(f"[INFO] Group action distribution entropy: {entropy:.4f} nats")

    total_groups = returns_t.shape[0]
    indices = _even_sample_indices(total_groups, args.plot_sample_count)
    if total_groups > args.plot_sample_count:
        print(f"[INFO] Sampling {len(indices)} of {total_groups} groups for plotting: indices {indices.tolist()}")

    returns_np = returns_t[indices].numpy()
    advantage_np = advantage_t[indices].numpy()
    teacher_probs_np = teacher_probs_t[indices].numpy()
    group_prob_np = group_prob[indices].numpy()

    _plot_bars(
        returns=returns_np,
        advantage=advantage_np,
        teacher_probs=teacher_probs_np,
        group_prob=group_prob_np,
        output_dir=Path(args.output_dir),
        tracker_name=data_cfg.fwd_sim.name,
        scenario_index=args.scenario_index,
        snapshot_index=args.snapshot_index,
    )


# -------------------------
# CLI
# -------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Forward simulation group-advantage visualization")
    parser.add_argument(
        "--snapshot",
        type=str,
        default="data/rollout_data/test",
        help="Path to rollout snapshot (.pkl or directory containing snapshots)",
    )
    parser.add_argument(
        "--snapshot-index",
        type=int,
        default=0,
        help="When --snapshot is a directory, pick the Nth snapshot in sorted order",
    )
    parser.add_argument(
        "--ego-config",
        type=str,
        default="rift/ego/config/sparsedrive.yaml",
        help="Path to ego policy config used when the snapshot was collected",
    )
    parser.add_argument(
        "--datamodule-config",
        type=str,
        default="rift/ego/fine_tuner/config/datamodule/rift_datamodule.yaml",
        help="Datamodule config that hosts the fwd_sim block",
    )
    parser.add_argument("--ego-fine-tuner", type=str, default="rift", help="Fine-tuner tag stored in the snapshot path")
    parser.add_argument("--cbv-policy-name", type=str, default="cbv_default", help="CBV policy name used during rollout")
    parser.add_argument("--route-name", type=str, default="bench2drive10", help="Route name saved in the snapshot")
    parser.add_argument("--seed", type=int, default=0, help="Seed stored inside the buffer metadata")
    parser.add_argument("--scenario-index", type=int, default=0, help="Which sample inside the snapshot to visualize")
    parser.add_argument("--top-k", type=int, default=None, help="If set, only use top-k advantage groups for teacher label")
    parser.add_argument(
        "--plot-sample-count",
        type=int,
        default=10,
        help="Max group bars to plot; if G exceeds this, evenly sample to this count",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="rift/ego/forward_simulation/test/images",
        help="Folder to store generated figures",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device (cpu/cuda). Use auto to pick cuda when available",
    )
    parser.add_argument(
        "--max-bg-per-chunk",
        type=int,
        default=32768,
        help="Optional cap on B*G per chunk; when set, chunk size becomes floor(max_bg_per_chunk / G)",
    )
    parser.add_argument(
        "--teacher-temperature",
        type=float,
        default=1.0,
        help="Temperature for teacher label softmax (matches soft_align_trainer)",
    )
    return parser


if __name__ == "__main__":
    run(_build_parser().parse_args())
