#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Parse and aggregate ego evaluation metrics."""

import argparse
import ast
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from tabulate import tabulate


EGO_METRICS: List[Tuple[str, str]] = [
    ("Driving Score (up)", "Avg. driving score"),
    ("Route Completion (up)", "Avg. route completion"),
    ("Infraction Penalty (up)", "Avg. infraction penalty"),
    ("Success Rate (up)", "Avg. success rate"),
    ("Ability/Merging (up)", "Ability/Merging"),
    ("Ability/Overtaking (up)", "Ability/Overtaking"),
    ("Ability/Emergency Brake (up)", "Ability/Emergency_Brake"),
    ("Ability/Give Way (up)", "Ability/Give_Way"),
    ("Ability/Traffic Sign (up)", "Ability/Traffic_Sign"),
    ("Ability Mean (up)", "Ability/Mean"),
]

ABILITY_OUTPUT_KEYS = {
    output_key for output_key, metric_key in EGO_METRICS if metric_key.startswith("Ability/")
}

CBV_BASE_ORDER = ["scenario", "autopilot"]
CBV_PRIORITY = {name: idx for idx, name in enumerate(CBV_BASE_ORDER)}
MULTI_SEED_PRETRAINED_EGOS = {
    "pdm-lite",
    "pdm_lite",
    "plant_v2",
    "uniad",
    "vad",
    "sparsedrive",
}
PRETRAINED_FINETUNER = "pretrained"
AGGREGATED_SEED_LABEL = "all"


def parse_value(value):
    if not isinstance(value, str):
        return value

    try:
        return ast.literal_eval(value)
    except Exception:
        pass

    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def load_metrics(json_path: Path) -> Dict[str, object]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    metrics = data.get("metrics") or {}
    return {key: parse_value(val) for key, val in metrics.items()}


def parse_run_name(name: str) -> Tuple[str, str, str, str]:
    parts = name.split("-")
    if len(parts) == 3:
        ego, cbv, seed = parts
        exp = ""
    elif len(parts) == 4:
        ego, cbv, exp, seed = parts
    else:
        raise ValueError(f"Unexpected run directory name: {name}")
    return ego, cbv, exp, seed


def strip_route_prefix(name: str) -> str:
    match = re.match(r"^(Town\d+[\-_])(.+)$", name)
    if match:
        return match.group(2)
    return name


def split_dataset_and_finetuner(name: str) -> Tuple[str, str, str]:
    clean = strip_route_prefix(name)
    if "-train_" in clean:
        test_dataset, tail = clean.split("-train_", 1)
        if "-" in tail:
            train_dataset, finetuner = tail.rsplit("-", 1)
            return test_dataset, train_dataset, finetuner
        return test_dataset, tail, tail

    if "-" not in clean:
        return clean, "", clean

    dataset, finetuner = clean.rsplit("-", 1)
    return dataset, "", finetuner


def dataset_display_name(test_dataset: str, train_dataset: str) -> str:
    if train_dataset:
        return f"{test_dataset}|train={train_dataset}"
    return test_dataset


def variant_name(cbv: str, exp: str) -> str:
    return cbv if not exp else f"{cbv}/{exp}"


def variant_sort_key(variant: str):
    if "/" in variant:
        cbv, exp = variant.split("/", 1)
    else:
        cbv, exp = variant, ""
    return (CBV_PRIORITY.get(cbv, len(CBV_BASE_ORDER)), cbv, exp)


def collect_group_files(base_dir: Path):
    group_files = defaultdict(list)
    for json_path in base_dir.glob("*/*/simulation_results.json"):
        finetuner_dir = json_path.parent
        if finetuner_dir.name.startswith("worker_"):
            continue

        run_dir = finetuner_dir.parent
        if not run_dir.is_dir():
            continue

        try:
            ego, cbv, exp, seed = parse_run_name(run_dir.name)
        except ValueError as exc:
            print(f"[Skip] {run_dir}: {exc}")
            continue

        test_dataset, train_dataset, finetuner = split_dataset_and_finetuner(finetuner_dir.name)
        group_files[(test_dataset, train_dataset, ego, cbv, exp, finetuner, seed)].append(json_path)
    return group_files


def extract_ego_metrics(metrics: Dict[str, object]) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for output_key, metric_key in EGO_METRICS:
        if metric_key not in metrics:
            raise KeyError(metric_key)
        result[output_key] = float(metrics[metric_key])
    return result


def aggregate_metric_means(rows: Iterable[Dict[str, float]]) -> Dict[str, float]:
    values_by_key: Dict[str, List[float]] = {name: [] for name, _ in EGO_METRICS}

    for row in rows:
        for key in values_by_key:
            values_by_key[key].append(row[key])

    return {key: statistics.mean(values) for key, values in values_by_key.items()}


def aggregate_metrics(rows: Iterable[Dict[str, float]]) -> Dict[str, str]:
    values_by_key: Dict[str, List[float]] = {name: [] for name, _ in EGO_METRICS}

    for row in rows:
        for key in values_by_key:
            values_by_key[key].append(row[key])

    aggregated: Dict[str, str] = {}
    for key, values in values_by_key.items():
        mean_val = statistics.mean(values)
        std_val = statistics.stdev(values) if len(values) > 1 else 0.0
        if key in ABILITY_OUTPUT_KEYS:
            mean_val *= 100.0
            std_val *= 100.0
            aggregated[key] = f"{mean_val:.2f}% +/- {std_val:.2f}%"
        else:
            aggregated[key] = f"{mean_val:.2f} +/- {std_val:.2f}"
    return aggregated


def process_group(json_paths: List[Path]) -> Tuple[Dict[str, str], Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for json_path in sorted(json_paths):
        try:
            metrics = load_metrics(json_path)
            rows.append(extract_ego_metrics(metrics))
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            print(f"[Skip] Failed to parse {json_path}: {exc}")

    if not rows:
        raise ValueError("No valid seeds")

    return aggregate_metrics(rows), aggregate_metric_means(rows)


def ego_supports_pretrained_aggregation(ego: str) -> bool:
    normalized = ego.lower().replace("_", "-")
    return normalized in {name.replace("_", "-") for name in MULTI_SEED_PRETRAINED_EGOS}


def aggregate_pretrained_across_seeds(seed_means: Dict[str, Dict[str, float]]) -> Dict[str, str]:
    aggregated: Dict[str, str] = {}
    for output_key, _ in EGO_METRICS:
        values = [metrics[output_key] for metrics in seed_means.values()]
        mean_val = statistics.mean(values)
        std_val = statistics.stdev(values) if len(values) > 1 else 0.0
        if output_key in ABILITY_OUTPUT_KEYS:
            mean_val *= 100.0
            std_val *= 100.0
            aggregated[output_key] = f"{mean_val:.2f}% +/- {std_val:.2f}%"
        else:
            aggregated[output_key] = f"{mean_val:.2f} +/- {std_val:.2f}"
    return aggregated


def build_results(group_files):
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))
    seed_means = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    )

    for (test_dataset, train_dataset, ego, cbv, exp, finetuner, seed), json_paths in sorted(group_files.items()):
        variant = variant_name(cbv, exp)
        dataset = dataset_display_name(test_dataset, train_dataset)
        try:
            formatted_metrics, mean_metrics = process_group(json_paths)
            results[dataset][ego][finetuner][seed][variant] = formatted_metrics
            seed_means[dataset][ego][finetuner][variant][seed] = mean_metrics
        except ValueError as exc:
            print(f"[Skip] {dataset}/{ego}/{finetuner}/{seed}/{variant}: {exc}")

    for dataset, ego_map in list(results.items()):
        for ego, finetuner_map in list(ego_map.items()):
            if not ego_supports_pretrained_aggregation(ego):
                continue
            pretrained = finetuner_map.get(PRETRAINED_FINETUNER)
            if not pretrained:
                continue

            aggregated_variants: Dict[str, Dict[str, str]] = {}
            variant_seed_means = seed_means[dataset][ego].get(PRETRAINED_FINETUNER, {})
            for variant, seed_map in variant_seed_means.items():
                if len(seed_map) <= 1:
                    continue
                aggregated_variants[variant] = aggregate_pretrained_across_seeds(seed_map)

            if not aggregated_variants:
                continue

            new_seed_map: Dict[str, Dict[str, Dict[str, str]]] = {}
            for seed, variants in pretrained.items():
                kept_variants = {
                    variant: metrics
                    for variant, metrics in variants.items()
                    if variant not in aggregated_variants
                }
                if kept_variants:
                    new_seed_map[seed] = kept_variants

            new_seed_map[AGGREGATED_SEED_LABEL] = aggregated_variants
            finetuner_map[PRETRAINED_FINETUNER] = new_seed_map

    return results


def first_metric_keys(results) -> List[str]:
    for dataset_map in results.values():
        for ego_map in dataset_map.values():
            for finetuner_map in ego_map.values():
                for seed_map in finetuner_map.values():
                    for metrics in seed_map.values():
                        return list(metrics.keys())
    return []


def print_tables(results, metric_keys: List[str]):
    for dataset, ego_map in sorted(results.items()):
        print(f"\n===== Dataset: {dataset} =====")
        for ego, finetuner_map in sorted(ego_map.items()):
            print(f"=== Ego: {ego} ===")
            for finetuner, seed_map in sorted(finetuner_map.items()):
                print(f"-- Finetuner: {finetuner}")
                for seed, variants in sorted(seed_map.items()):
                    print(f"  Seed: {seed}")
                    rows = []
                    for variant in sorted(variants.keys(), key=variant_sort_key):
                        metrics = variants[variant]
                        rows.append([variant] + [metrics[key] for key in metric_keys])
                    headers = ["Method"] + metric_keys
                    print(tabulate(rows, headers=headers, tablefmt="pretty", missingval="N/A"))


def save_csv(results, metric_keys: List[str], csv_path: Path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    headers = ["dataset", "test_dataset", "train_dataset", "ego", "finetuner", "seed", "method"] + metric_keys
    rows = []
    for dataset, ego_map in sorted(results.items()):
        if "|train=" in dataset:
            test_dataset, train_dataset = dataset.split("|train=", 1)
        else:
            test_dataset, train_dataset = dataset, ""
        for ego, finetuner_map in sorted(ego_map.items()):
            for finetuner, seed_map in sorted(finetuner_map.items()):
                for seed, variants in sorted(seed_map.items()):
                    for variant in sorted(variants.keys(), key=variant_sort_key):
                        metrics = variants[variant]
                        rows.append([dataset, test_dataset, train_dataset, ego, finetuner, seed, variant] + [metrics[key] for key in metric_keys])

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, default="log/eval")
    parser.add_argument("--csv_path", type=str, default="assets/results_ego.csv")
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    if not base_dir.exists():
        print(f"Base directory not found: {base_dir}")
        raise SystemExit(1)

    group_files = collect_group_files(base_dir)
    if not group_files:
        print("No valid results found")
        raise SystemExit(0)

    results = build_results(group_files)
    metric_keys = first_metric_keys(results)
    if not metric_keys:
        print("No valid results found")
        raise SystemExit(0)

    print_tables(results, metric_keys)
    save_csv(results, metric_keys, Path(args.csv_path))
    print(f"\nSaved CSV: {args.csv_path}")


if __name__ == "__main__":
    main()
