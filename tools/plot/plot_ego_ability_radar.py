#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot ego scenario-category metrics as 1x3 radar charts (seed0, scenario)."""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


FINETUNER_PRIORITY = {
    "craft_finetuner": 0,
    "reinforce_plus_finetuner": 1,
    "grpo_finetuner": 2,
    "ppo_finetuner": 3,
    "pretrained": 4,
}

FINETUNER_COLORS = {
    "craft_finetuner": "#a696bd",          # purple
    "grpo_finetuner": "#b478a3",           # pink
    "ppo_finetuner": "#b7c6df",            # blue
    "reinforce_plus_finetuner": "#697cab", # teal-green
    "pretrained": "#A9ADB5",               # gray
}

MARKERS = ["o", "^", "s", "D", "v", "P", "X"]

FINETUNER_LABEL_MAP = {
    "craft_finetuner": "CRAFT",
    "ppo_finetuner": "PPO",
    "reinforce_plus_finetuner": "REINFORCE++",
    "grpo_finetuner": "GRPO",
    "pretrained": "Pre-trained",
}

EGO_DISPLAY_MAP = {
    "sparsedrive_scorer": "(a) SparseDriveV2",
    "hip_ad": "(b) HiP-AD",
    "mind_drive": "(c) MindDrive",
}

SCENARIO_CATEGORY_GROUPS: Dict[str, Tuple[str, ...]] = {
    "Scenario/VRU Interaction (up)": (
        "CrossingBicycleFlow",
        "ParkingCrossingPedestrian",
        "VehicleTurningRoutePedestrian",
    ),
    "Scenario/Obstacle Avoidance (up)": (
        "HazardAtSideLane",
        "HazardAtSideLaneTwoWays",
    ),
    "Scenario/Intersection Turning (up)": (
        "NonSignalizedJunctionRightTurn",
        "SignalizedJunctionLeftTurnEnterFlow",
        "VanillaNonSignalizedTurn",
        "VanillaSignalizedTurnEncounterGreenLight",
    ),
    "Scenario/Emergency Handling (up)": (
        "ControlLoss",
        "HardBreakRoute",
        "OppositeVehicleRunningRedLight",
        "ParkingCutIn",
        "StaticCutIn",
    ),
    "Scenario/Highway Merging (up)": (
        "EnterActorFlow",
        "HighwayExit",
        "InterurbanAdvancedActorFlow",
        "MergerIntoSlowTraffic",
    ),
}

LOW_SIGNAL_SCENARIO_CATEGORY_GROUPS: Dict[str, Tuple[str, ...]] = {
    "Scenario/Flow Lane Change (up)": (
        "EnterActorFlow",
        "HighwayCutIn",
        "HighwayExit",
        "InterurbanActorFlow",
        "InterurbanAdvancedActorFlow",
        "MergerIntoSlowTraffic",
        "MergerIntoSlowTrafficV2",
        "ParkingExit",
        "SequentialLaneChange",
    ),
}

METRIC_ABBR_MAP = {
    "Scenario/VRU Interaction (up)": "VI",
    "Scenario/Obstacle Avoidance (up)": "OA",
    "Scenario/Intersection Turning (up)": "IT",
    "Scenario/Emergency Handling (up)": "EH",
    "Scenario/Highway Merging (up)": "HM",
    "Scenario/Flow Lane Change (up)": "FL",
}

SCENARIO_PREFIX = "Scenario/"
SCORE_MIN = 0.0
SCORE_MAX = 100.0
DEFAULT_TICK_STEP = 1.0
DEFAULT_RADAR_MIN_SCORE = 0.2
DEFAULT_RADAR_MAX_SCORE = 0.9
DEFAULT_TITLE_PAD = 50.0
DEFAULT_EVAL_ROOT = "log/eval"
DEFAULT_SCORE_KEY = "score_composed"
DEFAULT_RANGE_PADDING_RATIO = 0.02


def setup_style() -> None:
    """Apply the same color/typography style family as existing scaling plots."""

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 14,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "axes.edgecolor": "#4A4A4A",
            "axes.linewidth": 1.0,
            "axes.grid": True,
            "grid.color": "#D2CFD8",
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
            "grid.alpha": 0.75,
            "legend.frameon": False,
        }
    )


def finetuner_label(name: str) -> str:
    if name in FINETUNER_LABEL_MAP:
        return FINETUNER_LABEL_MAP[name]
    if name.endswith("_finetuner"):
        name = name[: -len("_finetuner")]
    return name.replace("_", " ").title()


def get_color(finetuner: str, idx: int, total: int) -> str:
    if finetuner in FINETUNER_COLORS:
        return FINETUNER_COLORS[finetuner]

    if total <= 1:
        return "#8D67B1"

    shades = plt.cm.Purples(np.linspace(0.35, 0.8, total))
    rgba = shades[idx]
    return "#{:02x}{:02x}{:02x}".format(
        int(rgba[0] * 255),
        int(rgba[1] * 255),
        int(rgba[2] * 255),
    )


def scenario_category_groups(include_low_signal_groups: bool) -> Dict[str, Tuple[str, ...]]:
    groups = dict(SCENARIO_CATEGORY_GROUPS)
    if include_low_signal_groups:
        groups.update(LOW_SIGNAL_SCENARIO_CATEGORY_GROUPS)
    return groups


def parse_eval_run_dir(run_dir: Path, dataset_pattern: str) -> Optional[Tuple[str, str]]:
    for finetuner in sorted(FINETUNER_PRIORITY, key=len, reverse=True):
        suffix = f"-{finetuner}"
        if not run_dir.name.endswith(suffix):
            continue

        dataset = run_dir.name[: -len(suffix)]
        if re.match(dataset_pattern, dataset):
            return dataset, finetuner

    return None


def mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        raise ValueError("Cannot compute mean of an empty sequence.")
    return float(sum(values) / len(values))


def record_score(record: Dict, score_key: str) -> float:
    scores = record.get("scores") or {}
    if score_key not in scores:
        raise KeyError(f"Score key '{score_key}' not found in route record.")
    return float(scores[score_key])


def collect_ego_finetuner_categories(
    eval_root: Path,
    ego: str,
    seed: str,
    dataset_pattern: str,
    method: str,
    score_key: str,
    category_groups: Dict[str, Tuple[str, ...]],
) -> Dict[str, Dict[str, float]]:
    """Collect raw route-level scores for one ego from simulation_results.json."""

    ego_dir = eval_root / f"{ego}-{method}-{seed}"
    if not ego_dir.exists():
        raise FileNotFoundError(f"Eval directory not found: {ego_dir}")

    results: Dict[str, Dict[str, float]] = {}
    for run_dir in sorted(ego_dir.iterdir()):
        if not run_dir.is_dir():
            continue

        parsed = parse_eval_run_dir(run_dir, dataset_pattern)
        if parsed is None:
            continue
        _, finetuner = parsed

        json_path = run_dir / "simulation_results.json"
        if not json_path.exists():
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        records = ((data.get("_checkpoint") or {}).get("records") or [])
        if not records:
            continue

        scenario_scores: Dict[str, List[float]] = {}
        for record in records:
            scenario_name = record.get("scenario_name")
            if not scenario_name:
                continue
            scenario_scores.setdefault(scenario_name, []).append(record_score(record, score_key))

        metric_values: Dict[str, float] = {}
        for metric, scenario_names in category_groups.items():
            scores = [
                score
                for scenario_name in scenario_names
                for score in scenario_scores.get(scenario_name, [])
            ]
            if not scores:
                raise ValueError(
                    f"No records found for metric={metric}, ego={ego}, finetuner={finetuner}"
                )
            metric_values[metric] = mean(scores)

        results[finetuner] = metric_values

    if not results:
        raise ValueError(f"No valid eval JSON rows found for ego={ego} in {ego_dir}")

    return results


def collect_all(
    eval_root: Path,
    egos: List[str],
    seed: str,
    dataset_pattern: str,
    method: str,
    score_key: str,
    include_low_signal_groups: bool,
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], List[str]]:
    """Return nested dict ego->finetuner->scenario-category metric."""

    by_ego: Dict[str, Dict[str, Dict[str, float]]] = {}
    category_groups = scenario_category_groups(include_low_signal_groups)

    for ego in egos:
        ego_data = collect_ego_finetuner_categories(
            eval_root=eval_root,
            ego=ego,
            seed=seed,
            dataset_pattern=dataset_pattern,
            method=method,
            score_key=score_key,
            category_groups=category_groups,
        )
        by_ego[ego] = ego_data

    metrics = list(category_groups.keys())
    if not metrics:
        raise ValueError("No scenario-category metrics found.")

    return by_ego, metrics


def compute_metric_bounds(
    ego_data: Dict[str, Dict[str, float]],
    metrics: List[str],
    tick_step: float,
    range_padding_ratio: float,
) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, bool]]:
    """Compute tight per-metric bounds for visual separation on each radar axis."""

    ranges: Dict[str, Tuple[float, float]] = {}
    flat_metrics: Dict[str, bool] = {}
    for metric in metrics:
        vals = [inf[metric] for inf in ego_data.values() if metric in inf]
        if not vals:
            ranges[metric] = (0.0, 0.0)
            flat_metrics[metric] = True
            continue

        metric_min = min(vals)
        metric_max = max(vals)
        flat_metrics[metric] = (metric_max - metric_min) <= 1e-12

        metric_span = metric_max - metric_min
        padding = max(tick_step * 0.5, metric_span * range_padding_ratio)
        padded_min = metric_min - padding
        padded_max = metric_max + padding

        lower = np.floor(padded_min / tick_step) * tick_step
        upper = np.ceil(padded_max / tick_step) * tick_step

        lower = max(SCORE_MIN, lower)
        upper = min(SCORE_MAX, upper)

        # Keep at least one physical tick interval to avoid divide-by-zero.
        if upper - lower < tick_step:
            upper = min(SCORE_MAX, lower + tick_step)
            if upper - lower < tick_step:
                lower = max(SCORE_MIN, upper - tick_step)

        ranges[metric] = (float(lower), float(upper))

    return ranges, flat_metrics


def normalize_infraction(value: float, metric_min: float, metric_max: float) -> float:
    """Map to [0, 1] by metric-specific dynamic bounds. Higher ability -> higher score."""

    span = metric_max - metric_min
    if span <= 1e-12:
        return 0.5
    score = (value - metric_min) / span
    return float(np.clip(score, 0.0, 1.0))


def map_to_radar_band(score: float, radar_min: float, radar_max: float) -> float:
    """Map normalized score in [0, 1] to display band [radar_min, radar_max]."""

    bounded = float(np.clip(score, 0.0, 1.0))
    return radar_min + bounded * (radar_max - radar_min)


def metric_label(metric: str) -> str:
    label = metric.replace(SCENARIO_PREFIX, "")
    label = label.replace(" (up)", "")
    return label


def metric_abbr(metric: str) -> str:
    return METRIC_ABBR_MAP.get(metric, metric.upper())


def sort_finetuners(names: List[str]) -> List[str]:
    return sorted(names, key=lambda x: (FINETUNER_PRIORITY.get(x, 99), x))


def polar_display_angle_deg(theta: float) -> float:
    """Convert radar theta to display angle in degrees (0: right, 90: up)."""

    # With theta_offset=pi/2 and clockwise direction.
    return (90.0 - np.degrees(theta)) % 360.0


def axis_label_offset(theta: float, distance: float = 20.0) -> Tuple[float, float, str, str]:
    """Return point offset and alignment for clean outer-axis labels."""

    display_deg = polar_display_angle_deg(theta)
    display_rad = np.deg2rad(display_deg)
    dx = float(distance * np.cos(display_rad))
    dy = float(distance * np.sin(display_rad))

    if dx > 4.0:
        ha = "left"
    elif dx < -4.0:
        ha = "right"
    else:
        ha = "center"

    if dy > 4.0:
        va = "bottom"
    elif dy < -4.0:
        va = "top"
    else:
        va = "center"

    return dx, dy, ha, va


def plot_radar(
    by_ego: Dict[str, Dict[str, Dict[str, float]]],
    metrics: List[str],
    output_path: Path,
    tick_step: float,
    range_padding_ratio: float,
    flat_metric_score: float,
    radar_min_score: float,
    radar_max_score: float,
    title_pad: float,
) -> Tuple[Path, Path]:
    setup_style()

    num_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False)
    angles = np.concatenate([angles, [angles[0]]])

    default_ego_order = ["sparsedrive_scorer", "hip_ad", "mind_drive"]
    ego_order = [ego for ego in default_ego_order if ego in by_ego]
    ego_order.extend([ego for ego in by_ego if ego not in default_ego_order])

    fig_width = max(6.5, 6.5 * len(ego_order))
    fig, axes = plt.subplots(
        1,
        len(ego_order),
        figsize=(fig_width, 6.8),
        subplot_kw={"projection": "polar"},
    )
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    all_finetuners = set()
    for ego_data in by_ego.values():
        all_finetuners.update(ego_data.keys())
    ordered_finetuners = sort_finetuners(list(all_finetuners))

    legend_handles: List[Line2D] = []
    legend_labels: List[str] = []

    for ax_idx, ego in enumerate(ego_order):
        ax = axes[ax_idx]
        ego_data = by_ego.get(ego, {})
        metric_bounds, flat_metrics = compute_metric_bounds(
            ego_data,
            metrics,
            tick_step=tick_step,
            range_padding_ratio=range_padding_ratio,
        )

        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_ylim(0.0, 1.0)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([])

        mid_score = (radar_min_score + radar_max_score) / 2.0
        ax.set_yticks([radar_min_score, mid_score, radar_max_score])
        ax.set_yticklabels([])
        ax.tick_params(axis="x", pad=8)

        ax.grid(color="#D2CFD8", linestyle="--", linewidth=0.8, alpha=0.8)
        ax.spines["polar"].set_color("#847D8F")
        ax.spines["polar"].set_linewidth(1.0)

        # Render axis labels with angle-aware horizontal alignment for better readability.
        for idx_metric, metric in enumerate(metrics):
            metric_min, metric_max = metric_bounds[metric]
            theta = angles[idx_metric]
            dx, dy, ha, va = axis_label_offset(theta, distance=20.0)

            ax.annotate(
                metric_abbr(metric),
                xy=(theta, 1.0),
                xytext=(dx, dy),
                textcoords="offset points",
                xycoords="data",
                fontsize=18,
                color="#6E6F70",
                ha=ha,
                va=va,
                fontweight="bold",
                clip_on=False,
                annotation_clip=False,
                zorder=6,
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "#FFFFFF",
                    "edgecolor": "none",
                    "alpha": 0.9,
                },
            )
            metric_name = metric_label(metric)
            text_dx = 1.0
            text_dy = - 16.0
            if metric_name == "Emergency Handling":
                text_dy -= 4.0
            if metric_name == "Intersection Turning":
                text_dx -= 6.0
                text_dy -= 4.0
            if metric_name == "Highway Merging":
                text_dx -= 2.0
            if metric_name == "Obstacle Avoidance":
                text_dx -= 1.0

            ax.annotate(
                f"{metric_min:.0f}-{metric_max:.0f}",
                xy=(theta, 1.0),
                xytext=(dx + text_dx, dy + text_dy),
                textcoords="offset points",
                xycoords="data",
                fontsize=12,
                color="#A8A3AF",
                ha=ha,
                va="top" if va != "bottom" else "bottom",
                clip_on=False,
                annotation_clip=False,
                zorder=5,
            )

        for idx, finetuner in enumerate(ordered_finetuners):
            if finetuner not in ego_data:
                continue

            inf = ego_data[finetuner]
            values = []
            for metric in metrics:
                metric_min, metric_max = metric_bounds[metric]
                val = inf.get(metric, metric_min)
                if flat_metrics.get(metric, False):
                    values.append(float(np.clip(flat_metric_score, radar_min_score, radar_max_score)))
                else:
                    base_score = normalize_infraction(val, metric_min, metric_max)
                    values.append(map_to_radar_band(base_score, radar_min_score, radar_max_score))
            values.append(values[0])

            color = get_color(finetuner, idx, len(ordered_finetuners))
            marker = MARKERS[idx % len(MARKERS)]

            ax.plot(
                angles,
                values,
                color=color,
                linewidth=2.0,
                marker=marker,
                markersize=6,
                alpha=0.95,
            )
            ax.fill(angles, values, color=color, alpha=0.10)

            if ax_idx == 0:
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        color=color,
                        linewidth=2.2,
                        linestyle="-",
                        marker=marker,
                        markersize=12,
                        markerfacecolor=color,
                        markeredgecolor="#FFFFFF",
                        markeredgewidth=0.7,
                    )
                )
                legend_labels.append(finetuner_label(finetuner))

        display_name = EGO_DISPLAY_MAP.get(ego, ego)
        ax.text(
            0.5,
            -0.1,
            display_name,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=24,
            color="#000000",
            fontweight="regular",
            clip_on=False,
        )

    fig.legend(
        list(reversed(legend_handles)),
        list(reversed(legend_labels)),
        loc="upper center",
        ncol=min(5, max(1, len(legend_labels))),
        bbox_to_anchor=(0.5, 0.96),
        fontsize=20,
        handlelength=2.0,
        columnspacing=1.2,
    )

    abbr_text = "   ".join(
        [f"{metric_abbr(m)}: {metric_label(m)}" for m in metrics]
    )
    fig.text(
        0.5,
        0.995,
        f"{abbr_text}",
        ha="center",
        va="top",
        fontsize=20,
        color="#6E6878",
        wrap=True,
    )

    fig.tight_layout(rect=[0.01, 0.10, 0.99, 0.82])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    base_output = output_path.with_suffix("") if output_path.suffix else output_path
    pdf_path = base_output.with_suffix(".pdf")
    png_path = base_output.with_suffix(".png")

    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    return pdf_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_root", type=str, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--dataset_pattern", type=str, default=r"^bench2drive220x1$")
    parser.add_argument("--seed", type=str, default="seed0")
    parser.add_argument("--method", type=str, default="scenario")
    parser.add_argument("--score_key", type=str, default=DEFAULT_SCORE_KEY)
    parser.add_argument("--tick_step", type=float, default=DEFAULT_TICK_STEP)
    parser.add_argument("--range_padding_ratio", type=float, default=DEFAULT_RANGE_PADDING_RATIO)
    parser.add_argument("--flat_metric_score", type=float, default=0.9)
    parser.add_argument("--radar_min_score", type=float, default=DEFAULT_RADAR_MIN_SCORE)
    parser.add_argument("--radar_max_score", type=float, default=DEFAULT_RADAR_MAX_SCORE)
    parser.add_argument("--title_pad", type=float, default=DEFAULT_TITLE_PAD)
    parser.add_argument(
        "--include_low_signal_groups",
        action="store_true",
        help="Also plot the low-signal Flow Lane Change category.",
    )
    parser.add_argument(
        "--egos",
        type=str,
        nargs="+",
        default=["sparsedrive_scorer", "hip_ad", "mind_drive"],
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="assets/radar/ego_ability_radar.pdf",
    )
    args = parser.parse_args()

    by_ego, metrics = collect_all(
        eval_root=Path(args.eval_root),
        egos=args.egos,
        seed=args.seed,
        dataset_pattern=args.dataset_pattern,
        method=args.method,
        score_key=args.score_key,
        include_low_signal_groups=args.include_low_signal_groups,
    )

    if args.radar_min_score >= args.radar_max_score:
        raise SystemExit("radar_min_score must be smaller than radar_max_score")

    output_path = Path(args.output_path)
    pdf_path, png_path = plot_radar(
        by_ego,
        metrics,
        output_path,
        tick_step=args.tick_step,
        range_padding_ratio=args.range_padding_ratio,
        flat_metric_score=args.flat_metric_score,
        radar_min_score=args.radar_min_score,
        radar_max_score=args.radar_max_score,
        title_pad=args.title_pad,
    )

    print(f"Egos: {', '.join(args.egos)}")
    print(f"Eval root: {args.eval_root}")
    print(f"Dataset pattern: {args.dataset_pattern}")
    print(f"Score key: {args.score_key}")
    print(f"Metrics ({len(metrics)}): {', '.join(metrics)}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
