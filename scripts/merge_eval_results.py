#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Merge evaluation outputs from multiple workers:
- gather simulation_results.json and distributions.pkl under worker_* directories
- recompute global statistics over all routes
- merge histogram snapshots into one distributions.pkl
"""
import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from rift.scenario.statistics_manager import StatisticsManager, to_route_record
from rift.scenario.tools.checkpoint_tools import fetch_dict


def find_worker_dirs(eval_dir: Path) -> List[Path]:
    return sorted([p for p in eval_dir.iterdir() if p.is_dir() and p.name.startswith("worker_")])


def load_json(path: Path) -> Dict:
    data = fetch_dict(path.as_posix())
    return data or {}


def merge_route_records(json_paths: List[Path]) -> Tuple[List, List, int]:
    """Collect records from all workers without altering their content.

    - Keep original record fields as-is (including index and meta).
    - Accumulate planned totals from each worker's progress[1].
    """
    all_records: List = []
    sensors = None
    planned_total = 0

    for json_path in sorted(json_paths):
        data = load_json(json_path)
        checkpoint = data.get("_checkpoint", {}) or {}
        records = checkpoint.get("records", []) or []
        progress = checkpoint.get("progress", []) or []

        if len(progress) == 2 and isinstance(progress[1], (int, float)):
            planned_total += int(progress[1])

        if sensors is None:
            sensors = data.get("sensors", []) or []

        for rec_dict in records:
            all_records.append(to_route_record(rec_dict))

    return all_records, sensors or [], planned_total


def load_snapshot(path: Path):
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fd:
            return pickle.load(fd)
    except Exception as exc:
        print(f"[Warning] Failed to load snapshot {path}: {exc}")
        return None


def merge_snapshots(target_scaffold: dict, snapshots: List[dict]) -> dict:
    merged = target_scaffold

    for snap in snapshots:
        if snap is None:
            continue
        # cbv counts
        for key, payload in snap.get("cbv", {}).items():
            ref = merged["cbv"][key]
            if not np.array_equal(ref["edges"], np.asarray(payload["edges"])):
                raise ValueError(f"CBV histogram edges mismatch for {key}")
            ref["counts"] += np.asarray(payload["counts"], dtype=np.int64)
        # ego counts
        for key, payload in snap.get("ego", {}).items():
            ref = merged["ego"][key]
            if not np.array_equal(ref["speed_edges"], np.asarray(payload["speed_edges"])):
                raise ValueError(f"Ego speed edges mismatch for {key}")
            if not np.array_equal(ref["metric_edges"], np.asarray(payload["metric_edges"])):
                raise ValueError(f"Ego metric edges mismatch for {key}")
            ref["counts"] += np.asarray(payload["counts"], dtype=np.int64)

    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge parallel evaluation outputs.")
    parser.add_argument("--eval_dir", required=True, type=Path, help="Path containing worker_* eval outputs")
    parser.add_argument("--output_dir", type=Path, help="Where to write merged results (default: eval_dir)")
    args = parser.parse_args()

    eval_dir = args.eval_dir.resolve()
    output_dir = (args.output_dir or eval_dir).resolve()

    worker_dirs = find_worker_dirs(eval_dir)
    if not worker_dirs:
        raise SystemExit(f"No worker_* directories found under {eval_dir}")

    json_paths = [p / "simulation_results.json" for p in worker_dirs if (p / "simulation_results.json").exists()]
    if not json_paths:
        raise SystemExit("No simulation_results.json files found to merge.")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Merge route records and recompute global stats
    aggregator = StatisticsManager(output_dir.as_posix())
    route_records, sensors, planned_total = merge_route_records(json_paths)
    if not route_records:
        raise SystemExit("Merged route record list is empty; nothing to aggregate.")

    aggregator._results.checkpoint.records = route_records
    total_routes = planned_total if planned_total > 0 else len(route_records)
    aggregator._total_routes = total_routes
    aggregator._results.checkpoint.progress = [len(route_records), total_routes]
    aggregator._results.sensors = sensors
    aggregator.compute_global_statistics()
    aggregator.validate_and_write_statistics(sensors_initialized=bool(sensors), crashed=False)

    dist_paths = [p / "distributions.pkl" for p in worker_dirs if (p / "distributions.pkl").exists()]

    # Merge distribution snapshots only when at least one worker produced them
    if not dist_paths:
        print("No distributions.pkl found among workers; skipping distribution merge.")
    else:
        snapshots = [load_snapshot(p) for p in dist_paths]
        if not any(snapshots):
            print("All distribution snapshots failed to load; skipping distribution merge.")
        else:
            scaffold = aggregator._build_distribution_snapshot(None)
            merged_snapshot = merge_snapshots(scaffold, snapshots)
            with open(output_dir / "distributions.pkl", "wb") as fd:
                pickle.dump(merged_snapshot, fd)

    print(f"Merged {len(worker_dirs)} workers into {output_dir}")
    print(f"Routes merged: {len(route_records)}")


if __name__ == "__main__":
    main()
