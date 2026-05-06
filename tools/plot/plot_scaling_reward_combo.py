#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compose scaling and reward plots into one compact paper-style figure."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/craftpolicy_mpl_cache")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import plot_reward as reward_plot
import plot_scaling as scaling_plot


def _save_figure_png_pdf(fig, stem: Path, dpi: int = 600):
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path, pdf_path


def _collect_reward_scenarios(target_dir: Path):
    return reward_plot._collect_reward_scenarios(target_dir)


def _load_scaling_curves(csv_path: Path, ego: str, dataset_prefix: str, method: str, base_token: str):
    rows = scaling_plot.load_rows(csv_path, ego, dataset_prefix, method)
    if not rows:
        raise ValueError("No matching scaling rows for the specified ego/dataset/method.")

    actual_base_token = base_token.strip() or scaling_plot.infer_base_token(rows, dataset_prefix)
    baseline_metrics = scaling_plot.select_pretrained_baseline(rows, dataset_prefix, actual_base_token)
    curves, skipped = scaling_plot.build_finetuner_curves(
        rows, dataset_prefix, actual_base_token, baseline_metrics
    )
    if not curves:
        raise ValueError("No complete scaling curves found.")
    return curves, skipped, actual_base_token


def _shared_legend_handles(finetuners):
    return reward_plot._build_finetuner_legend_handles(finetuners)


def _plot_scaling_metric(ax, curves, metric_key: str, ylabel: str):
    sorted_finetuners = sorted(curves.keys(), key=lambda name: (scaling_plot.FINETUNER_PRIORITY.get(name, 100), name))
    ax.set_facecolor("#FFFFFF")

    for idx, finetuner in enumerate(sorted_finetuners):
        point_map = curves[finetuner]
        x = np.array([scaling_plot.X_POS[name] for name in scaling_plot.X_ORDER], dtype=float)
        y = np.array([point_map[name][metric_key] for name in scaling_plot.X_ORDER], dtype=float)

        coeff = np.polyfit(x, y, deg=2)
        x_smooth = np.linspace(x.min(), x.max(), 200)
        y_smooth = np.polyval(coeff, x_smooth)

        color = reward_plot._method_color(finetuner)
        linestyle = reward_plot._method_linestyle(finetuner)
        marker = scaling_plot.MARKERS[idx % len(scaling_plot.MARKERS)]
        marker_size = 46
        if finetuner == "grpo_finetuner":
            marker_size = 80

        ax.plot(
            x_smooth,
            y_smooth,
            color=color,
            linewidth=2.4,
            linestyle=linestyle,
            alpha=0.96,
            solid_capstyle="round",
            dash_capstyle="round",
            zorder=2,
        )
        ax.scatter(
            x,
            y,
            s=marker_size,
            color=color,
            marker=marker,
            edgecolors="#FFFFFF",
            linewidths=0.8,
            zorder=3,
        )

    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xticks([scaling_plot.X_POS[name] for name in scaling_plot.X_ORDER])
    ax.set_xticklabels(scaling_plot.X_TICK_LABELS)
    ax.tick_params(axis="both", labelsize=9.5, colors="#333333")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_reward_curve_panel(ax, curve_rows):
    all_rewards = []
    max_rep = 0
    ax.set_facecolor("#FFFFFF")

    for row in curve_rows:
        stats = row["stats"]
        color = row["color"]
        linestyle = reward_plot._method_linestyle(row["finetuner"])
        if stats.has_confidence and stats.band_low is not None and stats.band_high is not None:
            ax.fill_between(
                stats.reps,
                stats.band_low,
                stats.band_high,
                color=color,
                alpha=0.16,
                linewidth=0,
                zorder=1,
            )
        ax.plot(
            stats.reps,
            stats.smooth_center,
            color=color,
            linewidth=2.95,
            linestyle=linestyle,
            solid_capstyle="round",
            dash_capstyle="round",
            zorder=3,
        )
        all_rewards.extend(stats.raw_center)
        max_rep = max(max_rep, max(stats.reps))

    if all_rewards and min(all_rewards) < 0 < max(all_rewards):
        ax.axhline(0.0, color="#8E8798", linestyle=":", linewidth=0.95, zorder=0)

    tick_values, axis_max = reward_plot._rep_tick_values(max_rep)
    ax.set_xlim(-0.35, axis_max + 0.55)
    ax.set_xticks(tick_values)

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
        ax.set_ylim(y_min - margin, y_max + margin)

    ax.set_xlabel("Scenario Repetition", fontsize=12)
    ax.set_ylabel("Episode reward", fontsize=12)
    ax.grid(True, axis="y", alpha=0.8)
    ax.grid(True, axis="x", alpha=0.45)
    ax.tick_params(axis="both", labelsize=9.5, colors="#333333")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_reward_eval_panel(ax, metric_rows):
    y_positions = np.arange(len(metric_rows))
    ax.set_facecolor("#FFFFFF")
    ax.set_axisbelow(True)

    for y_pos, row in zip(y_positions, metric_rows):
        color = row.get("eval_color", row["color"])
        metrics = row["metrics"]
        sr = metrics.success_rate
        ds = metrics.driving_score

        ax.hlines(y_pos, min(sr, ds), max(sr, ds), color=color, linewidth=2.4, alpha=0.34, zorder=1)
        ax.scatter(sr, y_pos, marker="s", s=42, facecolor="white", edgecolor=color, linewidth=1.4, zorder=3)
        ax.scatter(ds, y_pos, marker="o", s=52, facecolor=color, edgecolor="white", linewidth=0.9, zorder=4)
        ax.text(95.0, y_pos, f"{ds:.1f}/{sr:.1f}", va="center", ha="right", fontsize=8.15, color="#4A4A4A")

    ax.set_yticks(y_positions)
    ax.set_yticklabels([row["label"] for row in metric_rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 80)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Driving Score / Success Rate", fontsize=11)
    ax.grid(True, axis="x", alpha=0.58)
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="both", labelsize=9.5, colors="#333333")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for label in ax.get_yticklabels():
        if label.get_text() == "REINFORCE++":
            label.set_fontsize(7.0)


def _build_reward_rows(scenario_entry, smooth_factor: float):
    ordered_finetuners = sorted(scenario_entry["finetuners"].keys(), key=reward_plot._method_sort_key)
    curve_rows = []
    for finetuner in ordered_finetuners:
        stats = reward_plot._aggregate_rep_stats(scenario_entry["finetuners"][finetuner], smooth_factor)
        if stats is None:
            continue
        curve_rows.append(
            {
                "finetuner": finetuner,
                "label": reward_plot._finetuner_label(finetuner),
                "color": reward_plot._method_color(finetuner),
                "stats": stats,
            }
        )
    return ordered_finetuners, curve_rows


def plot_combo_figure(
    curves,
    scenario: str,
    scenario_entry,
    eval_dir: Path,
    output_dir: Path,
    smooth_factor: float,
):
    ordered_finetuners, curve_rows = _build_reward_rows(scenario_entry, smooth_factor)
    if not curve_rows:
        return None, None

    eval_metrics = reward_plot._collect_eval_metrics(eval_dir, scenario, ordered_finetuners)
    metric_rows = reward_plot._build_metric_rows(ordered_finetuners, curve_rows, eval_metrics)

    scaling_plot.setup_style()
    fig = plt.figure(figsize=(12, 2.6))
    fig.patch.set_facecolor("#FFFFFF")
    gs = fig.add_gridspec(1, 4, width_ratios=[1.1, 1.1, 1.4, 0.8], wspace=0.38)
    ax_scale_drive = fig.add_subplot(gs[0, 0])
    ax_scale_success = fig.add_subplot(gs[0, 1])
    ax_reward_curve = fig.add_subplot(gs[0, 2])
    ax_reward_eval = fig.add_subplot(gs[0, 3])

    for ax in [ax_scale_drive, ax_scale_success, ax_reward_curve, ax_reward_eval]:
        ax.set_facecolor("#FFFFFF")

    _plot_scaling_metric(ax_scale_drive, curves, scaling_plot.DRIVING_COL, "Driving Score")
    _plot_scaling_metric(ax_scale_success, curves, scaling_plot.SUCCESS_COL, "Success Rate")
    _plot_reward_curve_panel(ax_reward_curve, curve_rows)
    _plot_reward_eval_panel(ax_reward_eval, metric_rows)

    ax_scale_drive.set_xlabel("Bench2Drive Scale", fontsize=11)
    ax_scale_success.set_xlabel("Bench2Drive Scale", fontsize=11)

    # Draw a figure-level separator centered in the spacer column.
    spacer_bbox = gs[0, 2].get_position(fig)
    separator_x = spacer_bbox.x0 - 0.042
    separator_height = 0.8
    separator_y0 = 0.5 - separator_height / 2.0
    separator_y1 = 0.5 + separator_height / 2.0
    fig.add_artist(
        Line2D(
            [separator_x, separator_x],
            [separator_y0, separator_y1],
            transform=fig.transFigure,
            color="#B8B6BD",
            linewidth=2.0,
            linestyle=(0, (3.0, 3.0)),
            alpha=0.95,
            zorder=1,
        )
    )

    handles, labels = _shared_legend_handles(ordered_finetuners)
    reward_plot._add_standard_legend(
        fig,
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=min(4, len(labels)),
        bbox_transform=fig.transFigure,
    )
    reward_plot._add_standard_legend(
        fig,
        reward_plot._build_metric_legend_handles(),
        loc="upper right",
        bbox_to_anchor=(1.02, 1.02),
        ncol=2,
        bbox_transform=fig.transFigure,
        columnspacing=reward_plot.METRIC_LEGEND_COLUMN_SPACING,
        handletextpad=reward_plot.METRIC_LEGEND_HANDLE_TEXT_PAD,
    )

    fig.subplots_adjust(left=0.055, right=0.992, top=0.88, bottom=0.22, wspace=0.28)
    scaling_center = (ax_scale_drive.get_position().x0 + ax_scale_success.get_position().x1) / 2.0
    reward_center = (ax_reward_curve.get_position().x0 + ax_reward_eval.get_position().x1) / 2.0
    fig.text(scaling_center, -0.04, "(a) Scaling Behavior Across Fine-tuning Methods", ha="center", va="center", fontsize=16, color="#000000")
    fig.text(reward_center, -0.04, "(b) Training Dynamics and Final Performance", ha="center", va="center", fontsize=16, color="#000000")

    stem = output_dir / f"{scenario}_scaling_reward_combo"
    png_path, pdf_path = _save_figure_png_pdf(fig, stem, dpi=600)
    plt.close(fig)
    return pdf_path, png_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, default="assets/results_ego.csv")
    parser.add_argument("--ego", type=str, default="sparsedrive_scorer")
    parser.add_argument("--dataset_prefix", type=str, default="bench2drive")
    parser.add_argument("--method", type=str, default="scenario")
    parser.add_argument("--base_token", type=str, default="")
    parser.add_argument("--target_dir", type=str, default="log/collect_data/sparsedrive_scorer-scenario-seed1")
    parser.add_argument("--eval_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="assets/combo")
    parser.add_argument("--smooth_factor", type=float, default=0.95)
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    target_dir = Path(args.target_dir)
    eval_dir = Path(args.eval_dir) if args.eval_dir else reward_plot._infer_eval_dir(target_dir)

    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}")
    if not target_dir.exists():
        raise SystemExit(f"Target directory not found: {target_dir}")
    if not eval_dir.exists():
        raise SystemExit(f"Eval directory not found: {eval_dir}")

    curves, skipped, actual_base_token = _load_scaling_curves(
        csv_path=csv_path,
        ego=args.ego,
        dataset_prefix=args.dataset_prefix,
        method=args.method,
        base_token=args.base_token,
    )
    scenario_map = _collect_reward_scenarios(target_dir)
    if not scenario_map:
        raise SystemExit("No valid reward scenarios found.")

    for scenario in sorted(scenario_map.keys()):
        pdf_path, png_path = plot_combo_figure(
            curves=curves,
            scenario=scenario,
            scenario_entry=scenario_map[scenario],
            eval_dir=eval_dir,
            output_dir=Path(args.output_dir),
            smooth_factor=args.smooth_factor,
        )
        print(f"Base token: {actual_base_token}")
        if skipped:
            print(f"Skipped scaling finetuners: {', '.join(skipped)}")
        print(f"Saved PDF: {pdf_path}")
        print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
