#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot sparsedrive_scorer scaling curves from ego evaluation CSV."""

import argparse
import csv
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/craftpolicy_mpl_cache")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


DRIVING_COL = "Driving Score (up)"
SUCCESS_COL = "Success Rate (up)"
SEED_FILTER = "seed0"
X_ORDER = ["pretrained", "x1", "x2"]
X_POS = {name: idx for idx, name in enumerate(X_ORDER)}
X_TICK_LABELS = ["Pre-trained", "+x1", "+x2"]

FINETUNER_PRIORITY = {
    "craft_finetuner": 0,
    "grpo_finetuner": 1,
    "ppo_finetuner": 2,
    "reinforce_plus_finetuner": 3,
}

FINETUNER_COLORS = {
    "craft_finetuner": "#4B1D73",
    "grpo_finetuner": "#7F50A6",
    "ppo_finetuner": "#A779C7",
    "reinforce_plus_finetuner": "#C7A7DE",
}

MARKERS = ["o", "^", "s", "D", "v", "P", "X"]

FINETUNER_LABEL_MAP = {
    "craft_finetuner": "CRAFT",
    "ppo_finetuner": "PPO",
    "reinforce_plus_finetuner": "REINFORCE++",
    "grpo_finetuner": "GRPO",
}


def parse_mean(metric_text: str) -> float:
    """Extract the mean value from strings like '66.43 +/- 0.00'."""

    match = re.match(r"\s*([+-]?\d+(?:\.\d+)?)\s*\+/-\s*([+-]?\d+(?:\.\d+)?)", metric_text)
    if not match:
        raise ValueError(f"Unsupported metric format: {metric_text}")
    return float(match.group(1))


def parse_dataset_scale(dataset: str, dataset_prefix: str, base_token: str) -> Optional[int]:
    """Return 1/2 for bench2drive{token}x1/x2 style datasets, otherwise None."""

    dataset = dataset.split("-train_", 1)[0]
    pattern = re.compile(rf"^{re.escape(dataset_prefix)}{re.escape(base_token)}x(\d+)$")
    matched = pattern.match(dataset)
    if not matched:
        return None
    return int(matched.group(1))


def infer_base_token(rows: List[Dict[str, str]], dataset_prefix: str) -> str:
    """Infer the numeric token in bench2drive220x1/bench2drive220x2."""

    counts: Dict[str, int] = {}
    pattern = re.compile(rf"^{re.escape(dataset_prefix)}(\d+)x\d+$")
    for row in rows:
        dataset = row["dataset"].split("-train_", 1)[0]
        matched = pattern.match(dataset)
        if matched:
            token = matched.group(1)
            counts[token] = counts.get(token, 0) + 1

    if not counts:
        raise ValueError(
            f"Cannot infer base token from datasets under prefix '{dataset_prefix}'."
        )

    return max(counts.items(), key=lambda item: (item[1], item[0]))[0]


def load_rows(
    csv_path: Path,
    ego: str,
    dataset_prefix: str,
    method: str,
) -> List[Dict[str, str]]:
    """Load and filter rows for one ego/method/dataset prefix at seed0 only."""

    rows: List[Dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("ego") != ego:
                continue
            if row.get("method") != method:
                continue
            dataset = (row.get("dataset") or "").strip()
            if not dataset.startswith(dataset_prefix):
                continue
            # For legacy CSV files without a seed column, treat rows as seed0.
            row_seed = (row.get("seed") or SEED_FILTER).strip()
            if row_seed != SEED_FILTER:
                continue
            rows.append(row)

    return rows


def select_pretrained_baseline(
    rows: List[Dict[str, str]], dataset_prefix: str, base_token: str
) -> Dict[str, float]:
    """Pick one pretrained baseline shared by all finetuner curves."""

    preferred_datasets = [
        f"{dataset_prefix}{base_token}",
        f"{dataset_prefix}{base_token}x1",
    ]

    for dataset_name in preferred_datasets:
        for row in rows:
            if row.get("finetuner") == "pretrained" and row.get("dataset") == dataset_name:
                return {
                    DRIVING_COL: parse_mean(row[DRIVING_COL]),
                    SUCCESS_COL: parse_mean(row[SUCCESS_COL]),
                }

    for row in rows:
        if row.get("finetuner") == "pretrained" and row.get("dataset", "").startswith(
            f"{dataset_prefix}{base_token}"
        ):
            return {
                DRIVING_COL: parse_mean(row[DRIVING_COL]),
                SUCCESS_COL: parse_mean(row[SUCCESS_COL]),
            }

    raise ValueError("No pretrained baseline row was found for the requested ego/dataset.")


def build_finetuner_curves(
    rows: List[Dict[str, str]],
    dataset_prefix: str,
    base_token: str,
    baseline_metrics: Dict[str, float],
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], List[str]]:
    """Build three-point curves: pretrained baseline + x1 + x2 for each finetuner."""

    finetuner_points: Dict[str, Dict[str, Dict[str, float]]] = {}
    for row in rows:
        finetuner = row.get("finetuner", "")
        if finetuner in ("", "pretrained"):
            continue

        scale = parse_dataset_scale(row.get("dataset", ""), dataset_prefix, base_token)
        if scale not in (1, 2):
            continue

        key = f"x{scale}"
        finetuner_points.setdefault(finetuner, {})[key] = {
            DRIVING_COL: parse_mean(row[DRIVING_COL]),
            SUCCESS_COL: parse_mean(row[SUCCESS_COL]),
        }

    curves: Dict[str, Dict[str, Dict[str, float]]] = {}
    skipped: List[str] = []
    for finetuner, points in sorted(
        finetuner_points.items(),
        key=lambda item: (FINETUNER_PRIORITY.get(item[0], 100), item[0]),
    ):
        if "x1" not in points or "x2" not in points:
            skipped.append(finetuner)
            continue

        curves[finetuner] = {
            "pretrained": baseline_metrics,
            "x1": points["x1"],
            "x2": points["x2"],
        }

    return curves, skipped


def finetuner_label(finetuner: str) -> str:
    """Beautify legend text."""

    if finetuner in FINETUNER_LABEL_MAP:
        return FINETUNER_LABEL_MAP[finetuner]

    label = finetuner
    if label.endswith("_finetuner"):
        label = label[: -len("_finetuner")]
    return label.replace("_", " ").title()


def setup_style():
    """Apply a plotting style close to the provided reference figure."""

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.facecolor": "#F4F3F6",
            "figure.facecolor": "#F4F3F6",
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


def get_color(finetuner: str, idx: int, total: int) -> str:
    """Return purple shades; craft is the darkest."""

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


def plot_one_metric(
    ax,
    curves: Dict[str, Dict[str, Dict[str, float]]],
    metric_key: str,
    ylabel: str,
):
    """Plot scatter points and smooth quadratic curves per finetuner."""

    handles = []
    labels = []

    sorted_finetuners = sorted(
        curves.keys(),
        key=lambda name: (FINETUNER_PRIORITY.get(name, 100), name),
    )

    for idx, finetuner in enumerate(sorted_finetuners):
        point_map = curves[finetuner]
        x = np.array([X_POS[name] for name in X_ORDER], dtype=float)
        y = np.array([point_map[name][metric_key] for name in X_ORDER], dtype=float)

        coeff = np.polyfit(x, y, deg=2)
        x_smooth = np.linspace(x.min(), x.max(), 200)
        y_smooth = np.polyval(coeff, x_smooth)

        color = get_color(finetuner, idx, len(sorted_finetuners))
        marker = MARKERS[idx % len(MARKERS)]

        ax.plot(
            x_smooth,
            y_smooth,
            color=color,
            linewidth=2.2,
            alpha=0.95,
        )
        ax.scatter(
            x,
            y,
            s=80,
            color=color,
            marker=marker,
            edgecolors="#FFFFFF",
            linewidths=0.8,
            zorder=3,
        )

        handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=2.2,
                linestyle="-",
                marker=marker,
                markersize=10,
                markerfacecolor=color,
                markeredgecolor="#FFFFFF",
                markeredgewidth=0.8,
            )
        )
        labels.append(finetuner_label(finetuner))

    ax.set_ylabel(ylabel, fontsize=16)
    ax.set_xlabel("Bench2Drive Scale", fontsize=13)
    ax.set_xticks([X_POS[name] for name in X_ORDER])
    ax.set_xticklabels(X_TICK_LABELS)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=11, colors="#333333")
    ax.set_axisbelow(True)

    return handles, labels


def plot_curves(
    curves: Dict[str, Dict[str, Dict[str, float]]],
    output_path: Path,
):
    """Render two-panel figure and save both PDF and PNG."""

    setup_style()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), sharex=True)
    handles, labels = plot_one_metric(axes[0], curves, DRIVING_COL, "Driving Score")
    plot_one_metric(axes[1], curves, SUCCESS_COL, "Success Rate")

    axes[0].set_title("Driving Score vs. Data Scale", fontsize=15, color="#000000")
    axes[1].set_title("Success Rate vs. Data Scale", fontsize=15, color="#000000")

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(4, max(1, len(labels))),
        bbox_to_anchor=(0.5, 1.02),
        fontsize=16,
        handlelength=2.2,
        columnspacing=1.2,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    base_output = output_path.with_suffix("") if output_path.suffix else output_path
    pdf_path = base_output.with_suffix(".pdf")
    png_path = base_output.with_suffix(".png")

    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, default="assets/results_ego.csv")
    parser.add_argument(
        "--output_path",
        type=str,
        default="assets/scaling/ego_sparsedrive_scaling.pdf",
    )
    parser.add_argument("--ego", type=str, default="sparsedrive_scorer")
    parser.add_argument("--dataset_prefix", type=str, default="bench2drive")
    parser.add_argument("--method", type=str, default="scenario")
    parser.add_argument(
        "--base_token",
        type=str,
        default="",
        help="Numeric token after dataset prefix, e.g., 220 for bench2drive220x1.",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}")

    rows = load_rows(csv_path, args.ego, args.dataset_prefix, args.method)
    if not rows:
        raise SystemExit("No matching rows for the specified ego/dataset/method at seed0.")

    base_token = args.base_token.strip() or infer_base_token(rows, args.dataset_prefix)
    baseline_metrics = select_pretrained_baseline(rows, args.dataset_prefix, base_token)
    curves, skipped = build_finetuner_curves(rows, args.dataset_prefix, base_token, baseline_metrics)

    if not curves:
        raise SystemExit("No finetuner has complete pretrained+x1+x2 points to plot.")

    output_path = Path(args.output_path)
    pdf_path, png_path = plot_curves(curves, output_path)

    print(f"Base token: {base_token}")
    print(f"Plotted finetuners: {', '.join(curves.keys())}")
    if skipped:
        print(f"Skipped (missing x1/x2): {', '.join(skipped)}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
