#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot reward trajectories together with final evaluation metrics."""

import argparse
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/craftpolicy_mpl_cache")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


LABEL_MAP = {
    "craft_finetuner": "CRAFT",
    "ppo_finetuner": "PPO",
    "reinforce_plus_finetuner": "REINFORCE++",
    "grpo_finetuner": "GRPO",
    "pretrained": "Pre-trained",
}

COLOR_MAP = {
    "craft_finetuner": "#4B1D73",
    "grpo_finetuner": "#7F50A6",
    "ppo_finetuner": "#A779C7",
    "reinforce_plus_finetuner": "#C7A7DE",
    "pretrained": "#DDD0EC",
}

METHOD_PRIORITY = {
    "craft_finetuner": 0,
    "grpo_finetuner": 1,
    "ppo_finetuner": 2,
    "reinforce_plus_finetuner": 3,
    "pretrained": 4,
}

LINESTYLE_MAP = {
    "craft_finetuner": "-",
    "grpo_finetuner": (0, (6.0, 2.2)),
    "ppo_finetuner": (0, (3.6, 1.8)),
    "reinforce_plus_finetuner": (0, (1.2, 1.5)),
    "pretrained": "-",
}

METRIC_DARK = "#6F4AA5"
METRIC_LIGHT = "#B99BDD"
PRETRAINED_EVAL_GRAY = "#8E8E93"
LEGEND_FONT_SIZE = 12
LEGEND_HANDLE_LENGTH = 2.5
LEGEND_COLUMN_SPACING = 1.3
LEGEND_HANDLE_TEXT_PAD = 0.8
METRIC_LEGEND_COLUMN_SPACING = 0.6
METRIC_LEGEND_HANDLE_TEXT_PAD = 0.0


@dataclass
class RewardStats:
    reps: List[int]
    raw_center: List[float]
    smooth_center: List[float]
    band_low: Optional[List[float]]
    band_high: Optional[List[float]]
    has_confidence: bool


@dataclass
class EvalMetrics:
    success_rate: float
    driving_score: float
    matched_tokens: Tuple[str, ...]


def _configure_matplotlib_style():
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.facecolor": "#F4F3F6",
            "figure.facecolor": "#F4F3F6",
            "axes.edgecolor": "#4A4A4A",
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D2CFD8",
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "grid.alpha": 0.75,
            "legend.frameon": False,
            "savefig.facecolor": "#F4F3F6",
        }
    )


def _parse_route_line(line: str):
    parts = [part.strip() for part in line.strip().split(",")]
    kv = {}
    for part in parts:
        if ": " not in part:
            continue
        key, value = part.split(": ", 1)
        kv[key.strip()] = value.strip()

    required = ["episode", "route_id", "route_data_id", "town", "rep_index", "episode_reward"]
    if not all(key in kv for key in required):
        return None

    try:
        return {
            "episode": int(kv["episode"]),
            "route_id": int(kv["route_id"]),
            "route_data_id": int(kv["route_data_id"]),
            "town": kv["town"],
            "rep_index": int(kv["rep_index"]),
            "episode_reward": float(kv["episode_reward"]),
        }
    except ValueError:
        return None


def _load_route_data(route_file: Path):
    records = []
    seed_tag = next((part for part in route_file.parts if re.fullmatch(r"seed\d+", part)), None)
    with route_file.open("r", encoding="utf-8") as file_obj:
        for line in file_obj:
            parsed = _parse_route_line(line)
            if parsed and parsed["episode_reward"] != 0.0:
                parsed["seed_tag"] = seed_tag or "seed0"
                records.append(parsed)
    return records


def _smooth_series(values: Sequence[float], smooth_factor: float):
    if not values:
        return []
    smoothed = []
    last = float(values[0])
    for value in values:
        last = last * smooth_factor + (1.0 - smooth_factor) * float(value)
        smoothed.append(last)
    return smoothed


def _parse_scenario_finetuner(folder_name: str):
    if "-" not in folder_name:
        scenario_token = folder_name.strip() or "unknown_scenario"
        return scenario_token, scenario_token, "unknown_finetuner"

    scenario_token, finetuner = folder_name.split("-", 1)
    scenario_token = scenario_token.strip() or "unknown_scenario"
    finetuner = finetuner.strip() or "unknown_finetuner"

    scenario = re.sub(r"x\d+$", "", scenario_token) or scenario_token
    return scenario, scenario_token, finetuner


def _normalize_scenario_name(name: str) -> str:
    base = re.sub(r"x\d+$", "", name.strip())
    return base.replace("_", "").lower()


def _parse_eval_dir_name(folder_name: str):
    folder_name = folder_name.strip()
    pretrained_match = re.match(r"^(?P<eval_token>.+?)x(?P<eval_runs>\d+)-pretrained$", folder_name)
    if pretrained_match:
        eval_token = pretrained_match.group("eval_token")
        return {
            "scenario": _normalize_scenario_name(eval_token),
            "eval_token": eval_token,
            "eval_runs": int(pretrained_match.group("eval_runs")),
            "train_token": eval_token,
            "finetuner": "pretrained",
        }

    train_match = re.match(
        r"^(?P<eval_token>.+?)x(?P<eval_runs>\d+)-train_(?P<train_token>.+?)x(?P<train_repetitions>\d+)-(?P<finetuner>.+)$",
        folder_name,
    )
    if train_match:
        eval_token = train_match.group("eval_token")
        return {
            "scenario": _normalize_scenario_name(eval_token),
            "eval_token": eval_token,
            "eval_runs": int(train_match.group("eval_runs")),
            "train_token": train_match.group("train_token"),
            "finetuner": train_match.group("finetuner"),
        }

    legacy_match = re.match(r"^(?P<eval_token>.+?)x(?P<eval_runs>\d+)-(?P<finetuner>.+)$", folder_name)
    if legacy_match:
        eval_token = legacy_match.group("eval_token")
        return {
            "scenario": _normalize_scenario_name(eval_token),
            "eval_token": eval_token,
            "eval_runs": int(legacy_match.group("eval_runs")),
            "train_token": eval_token,
            "finetuner": legacy_match.group("finetuner"),
        }

    return None


def _finetuner_label(name: str):
    if name in LABEL_MAP:
        return LABEL_MAP[name]
    if name.endswith("_finetuner"):
        name = name[: -len("_finetuner")]
    return name.replace("_", " ").title()


def _method_sort_key(name: str):
    return (METHOD_PRIORITY.get(name, len(METHOD_PRIORITY)), _finetuner_label(name))


def _method_color(name: str):
    return COLOR_MAP.get(name, "#5F6B7A")


def _method_linestyle(name: str):
    return LINESTYLE_MAP.get(name, "-")


def _build_finetuner_legend_handles(finetuners: Sequence[str]):
    handles = []
    labels = []
    for finetuner in finetuners:
        handles.append(
            Line2D(
                [0],
                [0],
                color=_method_color(finetuner),
                linewidth=3.0,
                linestyle=_method_linestyle(finetuner),
                solid_capstyle="round",
                dash_capstyle="round",
            )
        )
        labels.append(_finetuner_label(finetuner))
    return handles, labels


def _build_metric_legend_handles():
    return [
        Line2D([0], [0], marker="o", linestyle="None", markersize=9, markerfacecolor=METRIC_DARK, markeredgecolor="white", label="Driving Score"),
        Line2D([0], [0], marker="s", linestyle="None", markersize=9, markerfacecolor="white", markeredgecolor=METRIC_DARK, label="Success Rate"),
    ]


def _add_standard_legend(
    container,
    handles,
    labels=None,
    *,
    loc: str,
    bbox_to_anchor,
    ncol: int,
    bbox_transform=None,
    columnspacing: float = LEGEND_COLUMN_SPACING,
    handletextpad: float = LEGEND_HANDLE_TEXT_PAD,
):
    legend_kwargs = {}
    if bbox_transform is not None:
        legend_kwargs["bbox_transform"] = bbox_transform
    return container.legend(
        handles=handles,
        labels=labels,
        loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        fontsize=LEGEND_FONT_SIZE,
        ncol=ncol,
        handlelength=LEGEND_HANDLE_LENGTH,
        columnspacing=columnspacing,
        handletextpad=handletextpad,
        borderaxespad=0.0,
        frameon=False,
        **legend_kwargs,
    )


def _aggregate_rep_stats(records, smooth_factor: float):
    rep_to_seed_rewards = defaultdict(lambda: defaultdict(list))
    for record in records:
        rep_to_seed_rewards[record["rep_index"]][record.get("seed_tag", "seed0")].append(record["episode_reward"])

    if not rep_to_seed_rewards:
        return None

    reps = sorted(rep_to_seed_rewards.keys())
    raw_center = []
    ci_half_width = []
    seed_counts = []

    for rep in reps:
        seed_to_rewards = rep_to_seed_rewards[rep]
        seed_means = np.asarray([np.mean(values) for values in seed_to_rewards.values()], dtype=float)
        raw_center.append(float(np.mean(seed_means)))
        seed_counts.append(int(seed_means.size))
        if seed_means.size > 1:
            sem = float(np.std(seed_means, ddof=1) / np.sqrt(seed_means.size))
            ci_half_width.append(1.96 * sem)
        else:
            ci_half_width.append(0.0)

    smooth_center = _smooth_series(raw_center, smooth_factor)
    has_confidence = max(seed_counts, default=0) > 1
    band_low = None
    band_high = None
    if has_confidence:
        smooth_half_width = _smooth_series(ci_half_width, min(max(smooth_factor, 0.20), 0.80))
        band_low = [smooth - delta for smooth, delta in zip(smooth_center, smooth_half_width)]
        band_high = [smooth + delta for smooth, delta in zip(smooth_center, smooth_half_width)]

    return RewardStats(
        reps=reps,
        raw_center=raw_center,
        smooth_center=smooth_center,
        band_low=band_low,
        band_high=band_high,
        has_confidence=has_confidence,
    )


def _parse_metric_value(value):
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    cleaned = value.strip().replace("%", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _load_eval_metrics(eval_file: Path):
    try:
        with eval_file.open("r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)
    except (OSError, json.JSONDecodeError):
        return None

    metrics = data.get("metrics") or {}
    success_rate = _parse_metric_value(metrics.get("Avg. success rate"))
    driving_score = _parse_metric_value(metrics.get("Avg. driving score"))

    if success_rate is None:
        success_rate = _parse_metric_value(
            (((data.get("_checkpoint") or {}).get("global_record") or {}).get("success_rate"))
        )
    if driving_score is None:
        driving_score = _parse_metric_value(
            ((((data.get("_checkpoint") or {}).get("global_record") or {}).get("scores_mean") or {}).get("score_composed"))
        )

    if success_rate is None or driving_score is None:
        return None

    return success_rate, driving_score


def _collect_eval_metrics(eval_dir: Optional[Path], scenario: str, finetuners: Sequence[str]):
    if eval_dir is None or not eval_dir.exists():
        return {}

    scenario_key = _normalize_scenario_name(scenario)
    candidate_map = defaultdict(list)

    for run_dir in sorted(path for path in eval_dir.iterdir() if path.is_dir()):
        parsed = _parse_eval_dir_name(run_dir.name)
        if parsed is None or parsed["scenario"] != scenario_key:
            continue

        eval_file = run_dir / "simulation_results.json"
        if not eval_file.exists():
            continue

        metrics = _load_eval_metrics(eval_file)
        if metrics is None:
            continue

        success_rate, driving_score = metrics
        candidate_map[parsed["finetuner"]].append(
            {
                "eval_runs": parsed["eval_runs"],
                "folder_name": run_dir.name,
                "success_rate": success_rate,
                "driving_score": driving_score,
            }
        )

    eval_map = {}
    ordered_eval_finetuners = list(finetuners)
    if "pretrained" not in ordered_eval_finetuners:
        ordered_eval_finetuners.append("pretrained")

    for finetuner in ordered_eval_finetuners:
        candidates = candidate_map.get(finetuner, [])
        if candidates:
            best = max(candidates, key=lambda item: (item["eval_runs"], item["folder_name"]))
            eval_map[finetuner] = EvalMetrics(
                success_rate=float(best["success_rate"]),
                driving_score=float(best["driving_score"]),
                matched_tokens=(best["folder_name"],),
            )
    return eval_map


def _build_metric_rows(ordered_finetuners: Sequence[str], curve_rows, eval_metrics):
    metric_rows = []
    curve_row_map = {row["finetuner"]: row for row in curve_rows}

    for finetuner in ordered_finetuners:
        matched_row = curve_row_map.get(finetuner)
        if matched_row is None or finetuner not in eval_metrics:
            continue
        metric_rows.append(
            {
                "label": matched_row["label"],
                "color": matched_row["color"],
                "metrics": eval_metrics[finetuner],
                "eval_color": PRETRAINED_EVAL_GRAY if finetuner == "pretrained" else matched_row["color"],
            }
        )

    if "pretrained" in eval_metrics:
        metric_rows.append(
            {
                "label": _finetuner_label("pretrained"),
                "color": _method_color("pretrained"),
                "metrics": eval_metrics["pretrained"],
                "eval_color": PRETRAINED_EVAL_GRAY,
            }
        )

    return metric_rows


def _infer_eval_dir(target_dir: Path):
    parts = list(target_dir.parts)
    if "collect_data" in parts:
        parts[parts.index("collect_data")] = "eval"
        return Path(*parts)
    return target_dir.parent / "eval" / target_dir.name


def _collect_reward_scenarios(target_dir: Path):
    scenario_map = {}
    run_folders = [path for path in target_dir.iterdir() if path.is_dir()]
    for run_dir in sorted(run_folders):
        scenario, scenario_token, finetuner = _parse_scenario_finetuner(run_dir.name)
        records = []
        for route_file in run_dir.rglob("route_info.txt"):
            records.extend(_load_route_data(route_file))
        if not records:
            continue

        entry = scenario_map.setdefault(scenario, {"tokens": set(), "finetuners": defaultdict(list)})
        entry["tokens"].add(scenario_token)
        entry["finetuners"][finetuner].extend(records)
    return scenario_map


def _rep_tick_step(max_rep: int):
    if max_rep <= 10:
        return 1
    if max_rep <= 20:
        return 2
    if max_rep <= 50:
        return 5
    return 10


def _rep_tick_values(max_rep: int):
    tick_step = _rep_tick_step(max_rep)
    axis_max = max_rep if max_rep % tick_step == 0 else max_rep + 1
    ticks = list(np.arange(0, axis_max + 1, tick_step))
    if ticks[-1] != axis_max:
        ticks.append(axis_max)
    return ticks, axis_max


def _plot_metric_panel(ax, metric_rows):
    y_positions = np.arange(len(metric_rows))
    ax.set_facecolor("#F4F3F6")
    ax.set_axisbelow(True)

    for y_pos, row in zip(y_positions, metric_rows):
        color = row.get("eval_color", row["color"])
        metrics = row["metrics"]
        sr = metrics.success_rate
        ds = metrics.driving_score

        ax.hlines(y_pos, min(sr, ds), max(sr, ds), color=color, linewidth=2.6, alpha=0.34, zorder=1)
        ax.scatter(sr, y_pos, marker="s", s=44, facecolor="white", edgecolor=color, linewidth=1.5, zorder=3)
        ax.scatter(ds, y_pos, marker="o", s=56, facecolor=color, edgecolor="white", linewidth=0.9, zorder=4)
        ax.text(70, y_pos, f"{ds:.1f}/{sr:.1f}", va="center", ha="left", fontsize=8.4, color="#4A4A4A")

    ax.set_yticks(y_positions)
    ax.set_yticklabels([row["label"] for row in metric_rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 80)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Score")
    ax.grid(True, axis="x", alpha=0.58)
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="both", labelsize=9.5, colors="#333333")
    for label in ax.get_yticklabels():
        if label.get_text() == "REINFORCE++":
            label.set_fontsize(8.8)


def plot_training_curves(
    target_dir: Path,
    output_dir: Path,
    smooth_factor: float,
    eval_dir: Optional[Path] = None,
    save_pdf: bool = False,
):
    _configure_matplotlib_style()

    run_folders = [path for path in target_dir.iterdir() if path.is_dir()]
    if not run_folders:
        print(f">> No subfolders found under {target_dir}")
        return

    scenario_map = _collect_reward_scenarios(target_dir)

    if not scenario_map:
        print(f">> No valid reward records found in {target_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    for scenario in sorted(scenario_map.keys()):
        scenario_entry = scenario_map[scenario]
        finetuner_records = scenario_entry["finetuners"]
        ordered_finetuners = sorted(finetuner_records.keys(), key=_method_sort_key)
        eval_metrics = _collect_eval_metrics(eval_dir, scenario, ordered_finetuners)

        curve_rows = []
        all_rewards = []
        max_rep = 0

        for finetuner in ordered_finetuners:
            stats = _aggregate_rep_stats(finetuner_records[finetuner], smooth_factor)
            if stats is None:
                continue
            curve_rows.append(
                {
                    "finetuner": finetuner,
                    "label": _finetuner_label(finetuner),
                    "color": _method_color(finetuner),
                    "stats": stats,
                }
            )
            all_rewards.extend(stats.raw_center)
            max_rep = max(max_rep, max(stats.reps))

        if not curve_rows:
            continue

        has_eval_metrics = any(row["finetuner"] in eval_metrics for row in curve_rows)
        if has_eval_metrics:
            fig = plt.figure(figsize=(7.35, 2.7), constrained_layout=True)
            grid_spec = fig.add_gridspec(1, 2, width_ratios=[3.46, 1.42], wspace=0.08)
            ax_curve = fig.add_subplot(grid_spec[0, 0])
            ax_metric = fig.add_subplot(grid_spec[0, 1])
        else:
            fig, ax_curve = plt.subplots(figsize=(5.2, 2.7), constrained_layout=True)
            ax_metric = None

        ax_curve.set_facecolor("#F4F3F6")

        legend_handles, legend_labels = _build_finetuner_legend_handles([row["finetuner"] for row in curve_rows])
        for row in curve_rows:
            stats = row["stats"]
            color = row["color"]
            linestyle = _method_linestyle(row["finetuner"])
            if stats.has_confidence and stats.band_low is not None and stats.band_high is not None:
                ax_curve.fill_between(
                    stats.reps,
                    stats.band_low,
                    stats.band_high,
                    color=color,
                    alpha=0.16,
                    linewidth=0,
                    zorder=1,
                )
            ax_curve.plot(
                stats.reps,
                stats.smooth_center,
                color=color,
                linewidth=3.15,
                linestyle=linestyle,
                solid_capstyle="round",
                dash_capstyle="round",
                zorder=3,
            )
        if all_rewards and min(all_rewards) < 0 < max(all_rewards):
            ax_curve.axhline(0.0, color="#8E8798", linestyle=":", linewidth=0.95, zorder=0)

        tick_values, axis_max = _rep_tick_values(max_rep)
        ax_curve.set_xlim(-0.35, axis_max + 0.55)
        ax_curve.set_xticks(tick_values)
        y_values = []
        for row in curve_rows:
            y_values.extend(row["stats"].smooth_center)
        if y_values:
            y_min = min(y_values)
            y_max = max(y_values)
            span = y_max - y_min
            margin = max(0.05 * span, 1e-6 if span == 0 else 0.0)
            if span == 0:
                margin = max(abs(y_min) * 0.05, 1.0)
            ax_curve.set_ylim(y_min - margin, y_max + margin)

        ax_curve.set_xlabel("Repeat Index")
        ax_curve.set_ylabel("Episode reward")
        ax_curve.grid(True, axis="y", alpha=0.8)
        ax_curve.grid(True, axis="x", alpha=0.45)
        ax_curve.tick_params(axis="both", labelsize=9.5, colors="#333333")

        _add_standard_legend(
            fig,
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.36, 1.1),
            ncol=min(4, len(curve_rows)),
            bbox_transform=fig.transFigure,
        )
        if ax_metric is not None:
            _add_standard_legend(
                fig,
                _build_metric_legend_handles(),
                loc="upper right",
                bbox_to_anchor=(0.992, 1.1),
                ncol=2,
                bbox_transform=fig.transFigure,
                columnspacing=METRIC_LEGEND_COLUMN_SPACING,
                handletextpad=METRIC_LEGEND_HANDLE_TEXT_PAD,
            )
        if ax_metric is not None:
            metric_rows = _build_metric_rows(ordered_finetuners, curve_rows, eval_metrics)
            _plot_metric_panel(ax_metric, metric_rows)

        output_stem = output_dir / f"{scenario}_reward_eval_overview"
        png_path = output_stem.with_suffix(".png")
        fig.savefig(png_path, dpi=600, bbox_inches="tight")
        if save_pdf:
            pdf_path = output_stem.with_suffix(".pdf")
            fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved scenario plot for scenario={scenario} -> {png_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target_dir",
        type=str,
        default="log/collect_data/sparsedrive_scorer-scenario-seed1",
        help="Folder that contains scenario-finetuner subfolders",
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        default=None,
        help="Evaluation directory that stores simulation_results.json files. Defaults to the matching log/eval path.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="assets/reward",
        help="Directory to save reward figures",
    )
    parser.add_argument(
        "--smooth_factor",
        type=float,
        default=0.95,
        help="EMA smoothing factor for the main trajectory",
    )
    parser.add_argument(
        "--save_pdf",
        action="store_true",
        help="Also save each figure as PDF for paper-ready use",
    )
    args = parser.parse_args()

    target_dir = Path(args.target_dir)
    if not target_dir.exists():
        print(f">> Skip {target_dir}, path not found")
        return

    eval_dir = Path(args.eval_dir) if args.eval_dir else _infer_eval_dir(target_dir)
    if not eval_dir.exists():
        print(f">> Eval directory not found: {eval_dir}. Plotting rewards without final evaluation panel.")
        eval_dir = None

    plot_training_curves(
        target_dir=target_dir,
        output_dir=Path(args.output_dir),
        smooth_factor=args.smooth_factor,
        eval_dir=eval_dir,
        save_pdf=args.save_pdf,
    )


if __name__ == "__main__":
    main()
