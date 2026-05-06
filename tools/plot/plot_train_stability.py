#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compact four-panel train-stability frontier on shared regularizers."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/craftpolicy_mpl_cache")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

try:
    import wandb
    from wandb.proto import wandb_internal_pb2
    from wandb.sdk.internal.datastore import DataStore
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"wandb is required to parse raw run logs: {exc}") from exc


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import plot_reward  # noqa: E402


wandb._assert_is_internal_process = True

EGO_ORDER = [
    "mind_drive-scenario-seed0",
    "hip_ad-scenario-seed0",
    "sparsedrive_scorer-scenario-seed0",
]

PANEL_LABELS = {
    "mind_drive-scenario-seed0": "(a) MindDrive KL Stability",
    "hip_ad-scenario-seed0": "(b) HiP-AD KL Stability",
    "sparsedrive_scorer-scenario-seed0": "(c) SparseDriveV2 KL Stability",
    "overall": "(d) Mean KL Stability",
    "advantage": "(e) Expected Advantage Stability",
}

EGO_DISPLAY_NAMES = {
    "mind_drive-scenario-seed0": "MindDrive",
    "hip_ad-scenario-seed0": "HiP-AD",
    "sparsedrive_scorer-scenario-seed0": "SparseDriveV2",
}

FINETUNER_ORDER = [
    "craft_finetuner",
    "grpo_finetuner",
    "ppo_finetuner",
    "reinforce_plus_finetuner",
]

COLOR_MAP = {
    "craft_finetuner": "#4B1D73",
    "grpo_finetuner": "#C7A7DE",
    "ppo_finetuner": "#c87ea5",
    "reinforce_plus_finetuner": "#f5c2db",
}

METRIC_DISTILL = "loss/train_loss_distill"
METRIC_KL = "loss/train_loss_kl"
METRIC_EXPECTED_ADV = "objective/train_expected_advantage"

PANEL_AXIS_LAYOUT = {
    "mind_drive-scenario-seed0": {
        "xlim": (0.32, 0.52),
        "ylim": (0.30, 0.46),
        "xticks": [0.32, 0.38, 0.44, 0.50],
        "yticks": [0.30, 0.35, 0.40, 0.45],
    },
    "hip_ad-scenario-seed0": {
        "xlim": (0.28, 0.58),
        "ylim": (0.30, 0.54),
        "xticks": [0.30, 0.38, 0.46, 0.54],
        "yticks": [0.30, 0.36, 0.42, 0.48, 0.54],
    },
    "sparsedrive_scorer-scenario-seed0": {
        "xlim": (0.10, 0.19),
        "ylim": (0.10, 0.19),
        "xticks": [0.10, 0.13, 0.16, 0.19],
        "yticks": [0.10, 0.13, 0.16, 0.19],
    },
    "overall": {
        "xlim": (0.29, 0.42),
        "ylim": (0.28, 0.37),
        "xticks": [0.30, 0.34, 0.38, 0.42],
        "yticks": [0.28, 0.31, 0.34, 0.37],
    },
}

METHOD_MARKER = "o"
METHOD_POINT_SIZE = 120

IDEAL_CORNER_COLOR = "#D8DEE9"
TITLE_COLOR = "#000000"
BETTER_REGION_RGB = np.array([205, 183, 246], dtype=float) / 255.0


def _method_color(finetuner: str) -> str:
    try:
        return COLOR_MAP[finetuner]
    except KeyError as exc:
        raise KeyError(f"Missing color for finetuner: {finetuner}") from exc


def _configure_style():
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10.5,
            "axes.titlesize": 11.6,
            "axes.labelsize": 11.2,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": "#4B4F58",
            "axes.linewidth": 0.95,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E6EAF0",
            "grid.linestyle": (0, (1.2, 2.4)),
            "grid.linewidth": 0.75,
            "grid.alpha": 1.0,
            "legend.frameon": False,
            "xtick.color": "#363A40",
            "ytick.color": "#363A40",
            "axes.labelcolor": "#1F2329",
            "axes.titlecolor": "#000000",
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
        }
    )


def _save_figure(fig, stem: Path, dpi: int = 600):
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path, pdf_path


def _metric_from_history(record_history) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for item in record_history.item:
        key = ".".join(item.nested_key) if item.nested_key else item.key
        value = json.loads(item.value_json)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[key] = float(value)
    return out


def _iter_run_files(root: Path) -> Iterable[Path]:
    yield from sorted(root.glob("*/*/iteration=*/wandb/offline-run-*/run-*.wandb"))


def _load_series(log_root: Path, dataset_token: str):
    series: Dict[Tuple[str, str, str], List[Tuple[int, float]]] = defaultdict(list)
    dataset_prefix = f"{dataset_token}-"
    tracked_metrics = (METRIC_DISTILL, METRIC_KL, METRIC_EXPECTED_ADV)

    for run_path in _iter_run_files(log_root):
        parts = run_path.parts
        ego = parts[-6]
        finetuner_dir = parts[-5]
        iteration_dir = parts[-4]
        if not finetuner_dir.startswith(dataset_prefix):
            continue
        finetuner = finetuner_dir[len(dataset_prefix) :]
        if finetuner not in FINETUNER_ORDER or not iteration_dir.startswith("iteration="):
            continue
        iteration = int(iteration_dir.split("=", 1)[1])

        datastore = DataStore()
        datastore.open_for_scan(str(run_path))
        history_rows: List[Dict[str, float]] = []
        while True:
            data = datastore.scan_data()
            if data is None:
                break
            record = wandb_internal_pb2.Record()
            record.ParseFromString(data)
            if record.WhichOneof("record_type") == "history":
                history_rows.append(_metric_from_history(record.history))

        if not history_rows:
            continue

        terminal = history_rows[-1]
        for metric in tracked_metrics:
            value = terminal.get(metric)
            if value is None or math.isnan(value):
                continue
            series[(ego, finetuner, metric)].append((iteration, value))

    for key in list(series.keys()):
        series[key] = sorted(series[key])
    return series


def _cv(values: List[float]) -> float:
    mean_value = statistics.fmean(values)
    return statistics.stdev(values) / abs(mean_value)


def _build_frontiers(series):
    frontiers: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for ego in EGO_ORDER:
        frontier = {}
        for finetuner in FINETUNER_ORDER:
            distill_vals = [value for _, value in series[(ego, finetuner, METRIC_DISTILL)]]
            kl_vals = [value for _, value in series[(ego, finetuner, METRIC_KL)]]
            frontier[finetuner] = (_cv(distill_vals), _cv(kl_vals))
        frontiers[ego] = frontier

    overall = {}
    for finetuner in FINETUNER_ORDER:
        overall[finetuner] = (
            statistics.fmean([frontiers[ego][finetuner][0] for ego in EGO_ORDER]),
            statistics.fmean([frontiers[ego][finetuner][1] for ego in EGO_ORDER]),
        )
    frontiers["overall"] = overall
    return frontiers


def _build_advantage_cv(series):
    advantage_cv = {}
    tracked_finetuners = ["craft_finetuner", "grpo_finetuner"]
    for ego in EGO_ORDER:
        point_map = {}
        for finetuner in tracked_finetuners:
            values = [value for _, value in series[(ego, finetuner, METRIC_EXPECTED_ADV)]]
            if len(values) < 2:
                raise SystemExit(f"Not enough expected-advantage values for {ego} / {finetuner}")
            point_map[finetuner] = _cv(values)
        advantage_cv[ego] = point_map
    return advantage_cv


def _tick_formatter(step: float):
    decimals = 2 if step < 0.1 else 1

    def _format(value, _pos):
        return f"{value:.{decimals}f}".rstrip("0").rstrip(".")

    return FuncFormatter(_format)


def _legend_handles():
    handles = []
    for finetuner in FINETUNER_ORDER:
        handles.append(
            Line2D(
                [0],
                [0],
                marker=METHOD_MARKER,
                markersize=8.4,
                markerfacecolor=_method_color(finetuner),
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.95,
                linestyle="None",
                label=plot_reward._finetuner_label(finetuner),
            )
        )
    return handles


def _advantage_legend_handles():
    handles = []
    for finetuner in ("craft_finetuner", "grpo_finetuner"):
        handles.append(
            Line2D(
                [0],
                [0],
                marker='s',
                markersize=8.4,
                markerfacecolor=_method_color(finetuner),
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.95,
                linestyle="None",
                label=plot_reward._finetuner_label(finetuner),
            )
        )
    return handles


def _best_method(frontier: Dict[str, Tuple[float, float]], layout: Dict[str, Tuple[float, float]]):
    x_min, x_max = layout["xlim"]
    y_min, y_max = layout["ylim"]
    x_span = max(x_max - x_min, 1e-8)
    y_span = max(y_max - y_min, 1e-8)

    def _score(name: str):
        x_val, y_val = frontier[name]
        x_norm = (x_val - x_min) / x_span
        y_norm = (y_val - y_min) / y_span
        return x_norm * x_norm + y_norm * y_norm

    return min(FINETUNER_ORDER, key=_score)


def _draw_better_region(ax, x_min: float, x_max: float, y_min: float, y_max: float):
    x_span = x_max - x_min
    y_span = y_max - y_min
    coords = np.linspace(0.0, 1.0, 240)
    xx, yy = np.meshgrid(coords, coords)
    radial = np.clip(1.0 - np.sqrt(xx**2 + yy**2) / 0.95, 0.0, 1.0)
    alpha = 0.6 * np.power(radial, 1.01)

    image = np.zeros((coords.size, coords.size, 4), dtype=float)
    image[..., :3] = BETTER_REGION_RGB
    image[..., 3] = alpha

    ax.imshow(
        image,
        extent=(x_min, x_min + 0.32 * x_span, y_min, y_min + 0.32 * y_span),
        origin="lower",
        interpolation="bicubic",
        zorder=0,
        aspect="auto",
    )


def _draw_direction_cues(ax, x_min: float, x_max: float, y_min: float, y_max: float):
    x_span = x_max - x_min
    y_span = y_max - y_min

    ax.annotate(
        "better",
        xy=(x_min + 0.60 * x_span, y_min + 0.08 * y_span),
        xytext=(x_min + 0.80 * x_span, y_min + 0.08 * y_span),
        fontsize=8.6,
        color="#8A7BA8",
        fontstyle="italic",
        ha="center",
        va="center",
        arrowprops={
            "arrowstyle": "-|>",
            "color": "#A894CB",
            "lw": 1.0,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 9,
        },
        zorder=1.4,
    )
    ax.annotate(
        "better",
        xy=(x_min + 0.09 * x_span, y_min + 0.60 * y_span),
        xytext=(x_min + 0.09 * x_span, y_min + 0.80 * y_span),
        fontsize=8.6,
        color="#8A7BA8",
        fontstyle="italic",
        ha="center",
        va="center",
        rotation=90,
        arrowprops={
            "arrowstyle": "-|>",
            "color": "#A894CB",
            "lw": 1.0,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 9,
        },
        zorder=1.4,
    )


def _draw_vertical_better_cue(ax, x_min: float, x_max: float, y_min: float, y_max: float):
    x_span = x_max - x_min
    y_span = y_max - y_min
    ax.annotate(
        "better",
        xy=(x_min + 0.09 * x_span, y_min + 0.60 * y_span),
        xytext=(x_min + 0.09 * x_span, y_min + 0.80 * y_span),
        fontsize=8.6,
        color="#8A7BA8",
        fontstyle="italic",
        ha="center",
        va="center",
        rotation=90,
        arrowprops={
            "arrowstyle": "-|>",
            "color": "#A894CB",
            "lw": 1.0,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 9,
        },
        zorder=1.4,
    )


def _draw_best_glow(ax, x_val: float, y_val: float, color: str):
    ax.scatter(x_val, y_val, s=620, color=color, alpha=0.08, linewidths=0, zorder=2)
    ax.scatter(x_val, y_val, s=400, color=color, alpha=0.12, linewidths=0, zorder=2)
    ax.scatter(x_val, y_val, s=240, color="#FFFFFF", alpha=0.16, linewidths=0, zorder=2)


def _draw_panel_title(ax, text: str):
    ax.text(
        0.5,
        -0.305,
        text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=14,
        color=TITLE_COLOR,
    )


def _plot_advantage_panel(ax, advantage_cv, formatter):
    ego_keys = EGO_ORDER
    x_pos = np.arange(len(ego_keys), dtype=float)
    width = 0.26
    methods = ["craft_finetuner", "grpo_finetuner"]
    offsets = [-0.16, 0.16]
    values = [advantage_cv[ego][method] for ego in ego_keys for method in methods]
    y_min = min(values)
    y_max = max(values)
    ax.set_box_aspect(0.82)

    grouped_values = {}
    for method, offset in zip(methods, offsets):
        color = _method_color(method)
        bar_values = [advantage_cv[ego][method] for ego in ego_keys]
        grouped_values[method] = bar_values
        bars = ax.bar(
            x_pos + offset,
            bar_values,
            width=width,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.95,
            zorder=3,
        )

    lower = max(0.0, math.floor((y_min - 0.025) / 0.02) * 0.02)
    upper = math.ceil((y_max + 0.045) / 0.02) * 0.02
    tick_step = 0.04
    yticks = np.arange(lower, upper + 1e-9, tick_step)
    _draw_vertical_better_cue(ax, -0.5, len(ego_keys) - 0.5, lower, upper)

    for idx, ego in enumerate(ego_keys):
        craft_val = grouped_values["craft_finetuner"][idx]
        grpo_val = grouped_values["grpo_finetuner"][idx]
        drop_pct = (grpo_val - craft_val) / grpo_val * 100.0
        x_left = x_pos[idx] + offsets[0]
        x_right = x_pos[idx] + offsets[1]
        y_bracket = max(craft_val, grpo_val) + 0.018
        ax.plot([x_left, x_left, x_right, x_right], [y_bracket - 0.007, y_bracket, y_bracket, y_bracket - 0.007], color="#9A9AA1", linewidth=0.9, zorder=4)
        ax.text(
            x_pos[idx],
            y_bracket + 0.006,
            f"CRAFT ↓ {drop_pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7,
            color="#8C8C92",
            zorder=5,
        )

    ax.set_ylim(lower, upper)
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(formatter(yticks[1] - yticks[0] if len(yticks) > 1 else tick_step))
    ax.set_xticks(x_pos)
    ax.set_xticklabels([EGO_DISPLAY_NAMES[ego] for ego in ego_keys], fontsize=9.0)
    ax.set_xlabel("Driving Policy", fontsize=10.3, labelpad=7)
    ax.set_ylabel("Expected Advantage Coefficient of Variation", fontsize=9, labelpad=5)
    ax.grid(True, axis="y")
    ax.grid(False, axis="x")
    ax.tick_params(axis="both", labelsize=9.0, length=3.2, width=0.85)
    ax.set_axisbelow(True)
    _draw_panel_title(ax, PANEL_LABELS["advantage"])


def _plot_panel(ax, key: str, frontier: Dict[str, Tuple[float, float]], formatter):
    layout = PANEL_AXIS_LAYOUT[key]
    x_min, x_max = layout["xlim"]
    y_min, y_max = layout["ylim"]
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_box_aspect(0.82)

    x_span = x_max - x_min
    y_span = y_max - y_min
    _draw_better_region(ax, x_min, x_max, y_min, y_max)
    _draw_direction_cues(ax, x_min, x_max, y_min, y_max)
    ax.plot(
        [x_min, x_min + 0.14 * x_span],
        [y_min, y_min],
        color=IDEAL_CORNER_COLOR,
        linewidth=1.05,
        zorder=1,
    )
    ax.plot(
        [x_min, x_min],
        [y_min, y_min + 0.14 * y_span],
        color=IDEAL_CORNER_COLOR,
        linewidth=1.05,
        zorder=1,
    )

    best_finetuner = _best_method(frontier, layout)
    best_x, best_y = frontier[best_finetuner]
    _draw_best_glow(ax, best_x, best_y, _method_color(best_finetuner))

    for finetuner in FINETUNER_ORDER:
        x_val, y_val = frontier[finetuner]
        color = _method_color(finetuner)

        ax.scatter(
            x_val,
            y_val,
            s=METHOD_POINT_SIZE,
            color=color,
            marker=METHOD_MARKER,
            edgecolors="#FFFFFF",
            linewidths=0.95,
            zorder=3,
        )

    x_step = layout["xticks"][1] - layout["xticks"][0]
    y_step = layout["yticks"][1] - layout["yticks"][0]
    ax.set_xticks(layout["xticks"])
    ax.set_yticks(layout["yticks"])
    ax.xaxis.set_major_formatter(formatter(x_step))
    ax.yaxis.set_major_formatter(formatter(y_step))
    ax.set_xlabel("Distillation Coefficient of Variation", fontsize=10, labelpad=7)
    ax.tick_params(axis="both", labelsize=9.0, length=3.2, width=0.85)
    ax.grid(True, axis="both")
    ax.set_axisbelow(True)
    _draw_panel_title(ax, PANEL_LABELS[key])


def build_figure(frontiers, advantage_cv, output_stem: Path):
    _configure_style()

    panel_keys = EGO_ORDER + ["overall"]

    fig = plt.figure(figsize=(16, 4.0))
    fig.patch.set_facecolor("#FFFFFF")
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 1.0, 1.0, 1.2], wspace=0.2)
    axes = [fig.add_subplot(gs[0, idx]) for idx in range(5)]

    for ax, key in zip(axes[:4], panel_keys):
        _plot_panel(ax, key, frontiers[key], _tick_formatter)
    _plot_advantage_panel(axes[4], advantage_cv, _tick_formatter)

    fig.legend(
        handles=_legend_handles(),
        loc="upper left",
        bbox_to_anchor=(0.02, 0.95),
        ncol=4,
        fontsize=12,
        handlelength=0.9,
        handletextpad=0.6,
        columnspacing=1.15,
    )
    fig.legend(
        handles=_advantage_legend_handles(),
        loc="upper right",
        bbox_to_anchor=(1.0, 0.95),
        bbox_transform=fig.transFigure,
        ncol=2,
        fontsize=12,
        handlelength=0.9,
        handletextpad=0.6,
        columnspacing=1.15,
        frameon=False,
    )
    fig.supylabel("Regularization Coefficient of Variation", x=0.035, y=0.56, fontsize=10.0)

    fig.subplots_adjust(left=0.07, right=0.995, top=0.84, bottom=0.34)
    return _save_figure(fig, output_stem, dpi=600)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_root", type=str, default="log/train_ego")
    parser.add_argument("--dataset", type=str, default="bench2drive220x1")
    parser.add_argument("--output_stem", type=str, default="assets/train_stability/train_stability")
    args = parser.parse_args()

    series = _load_series(Path(args.log_root), args.dataset)
    if not series:
        raise SystemExit(f"No matching run logs found for {args.dataset}")

    frontiers = _build_frontiers(series)
    advantage_cv = _build_advantage_cv(series)
    png_path, pdf_path = build_figure(frontiers, advantage_cv, Path(args.output_stem))
    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")


if __name__ == "__main__":
    main()
