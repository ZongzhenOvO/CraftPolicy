#!/usr/bin/env python
# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import argparse
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from lightning.pytorch.utilities import rank_zero_only
from rift.ego.fine_tuner.base_finetuner import FineTuner
from rift.ego.fine_tuner.registry import build_fine_tuner
from rift.ego.fine_tuner.utils import resolve_fine_tuner_spec
from rift.gym_carla.buffer.ego_rollout_buffer import EgoRolloutBuffer
from rift.util.logger import Logger
from rift.util.run_util import load_config
from rift.util.torch_util import set_seed

ConfigDict = Dict[str, Any]

# Ensure all Logger output is rank-zero only without touching logger.py
Logger.log = rank_zero_only(Logger.log)  # type: ignore[method-assign]
Logger.save_config = rank_zero_only(Logger.save_config)  # type: ignore[method-assign]
Logger.log_route_info = rank_zero_only(Logger.log_route_info)  # type: ignore[method-assign]

SYNC_READY_PATTERN = re.compile(r"\.sync_ready_round_(\d+)_worker_(\d+)\.txt$")
SYNC_DONE_PATTERN = re.compile(r"\.sync_round_done_(\d+)\.txt$")
SYNC_WORKER_DONE_PATTERN = re.compile(r"\.sync_worker_done_(\d+)\.txt$")


@dataclass(frozen=True)
class ReadySignal:
    round_id: int
    worker_id: int
    marker_path: Path
    buffer_path: Path
    policy_version: Optional[int]


@dataclass
class PendingBatch:
    policy_version: Optional[int] = None
    ready_signals: List[ReadySignal] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.ready_signals)

    def contains_round(self, round_id: int) -> bool:
        return any(item.round_id == round_id for item in self.ready_signals)

    @property
    def round_span(self) -> str:
        if not self.ready_signals:
            return "-"
        first_round = self.ready_signals[0].round_id
        last_round = self.ready_signals[-1].round_id
        if first_round == last_round:
            return str(first_round)
        return f"{first_round}-{last_round}"

    def add_round(self, round_ready: List[ReadySignal]) -> None:
        if not round_ready:
            return

        round_policy_version = _get_round_policy_version(round_ready)
        if self.policy_version is None:
            self.policy_version = round_policy_version
        elif round_policy_version != self.policy_version:
            raise RuntimeError(
                "Pending batch mixes collector policy versions: "
                f"pending={self.policy_version}, round={round_policy_version}, "
                f"round_id={round_ready[0].round_id}"
            )

        self.ready_signals.extend(round_ready)

    def clear(self) -> None:
        self.policy_version = None
        self.ready_signals.clear()



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline Trainer for E2E Agent")
    parser.add_argument('--ego_cfg', type=str, required=True, help='Ego agent configuration file name (e.g. sparsedrive.yaml)')
    parser.add_argument('--cbv_cfg', type=str, required=True, help='CBV agent configuration file name (e.g. autopilot.yaml)')
    parser.add_argument('--ego_fine_tuner', type=str, default='rift', choices=['ppo', 'craft', 'rift', 'reinforce_plus', 'grpo', 'soft_align'], help='Ego fine-tuner type')
    parser.add_argument('--mode', '-m', type=str, default='train_ego')
    parser.add_argument('--buffer_root', type=str, required=True, help='Directory to watch for rollout buffers')
    parser.add_argument('--seed', '-s', type=int, default=0, help='Random seed')
    parser.add_argument('--route_name', type=str, default='bench2drive220', help='name of the route set')
    parser.add_argument('--route_dir_prefix', type=str, default='rift/scenario/route', help='prefix path to route directories')
    parser.add_argument('--train_repetitions', '-rep', type=int, default=1, help='Number of train repetitions per route.')
    parser.add_argument('--min_files', type=int, default=3, help='Minimum number of buffer files to merge for a training step')
    parser.add_argument('--scan_interval', type=int, default=20, help='Time to sleep between scans (seconds)')
    parser.add_argument('--max_version_lag', type=int, default=1, help='Maximum allowed trainer-collector version lag during async collection')
    parser.add_argument('--ROOT_DIR', type=str, default=Path(__file__).resolve().parents[3], help='Root directory of the project')
    parser.add_argument('--output_dir', type=str, default='log', help='Base logging directory')
    parser.add_argument('--exp_name', type=str, default='', help='Optional experiment name for logging')
    parser.add_argument('--resume', dest='resume', action='store_true', help='Resume from latest checkpoint if available (default)')
    parser.add_argument('--no_resume', dest='resume', action='store_false', help='Start from pretrained weights and clear fine-tuned checkpoints')
    parser.add_argument('--keep_buffers', action='store_true', help='Retain processed rollout buffer files instead of deleting them (default: delete)')
    parser.add_argument('--use_ego_pre_ckpt', '-pre_ego_ckpt', action='store_true', default=False, help='whether to load the pretrained ego checkpoint')
    parser.add_argument('--use_cbv_pre_ckpt', '-pre_cbv_ckpt', action='store_true', default=False, help='whether to load the pretrained cbv checkpoint')
    parser.add_argument('--pretrain_ego', '-pre_ego', type=str, default='pdm_lite', choices=['pdm_lite', 'plant', 'expert'])
    parser.add_argument('--pretrain_cbv', '-pre_cbv', type=str, default='autopilot', choices=['ppo', 'autopilot', 'frea', 'fppo_rs'])
    parser.add_argument('--pretrain_exp_name', '-pre_exp', type=str, default='')
    parser.add_argument('--pretrain_seed', type=int, default=0)
    parser.add_argument('--frame_rate', '-fps', type=float, default=10.0, help='Frame rate for training and logging')
    parser.set_defaults(resume=True, keep_buffers=False)

    # Lightning trainer overrides
    parser.add_argument('--devices', type=str, default=None, help='Lightning devices number or list override (e.g. 4 or "[0,1,2,3]")')
    parser.add_argument('--strategy', type=str, default=None, help='Lightning strategy override (e.g. ddp, auto)')
    parser.add_argument('--precision', type=str, default=None, help='Training precision override (16, 32, bf16, etc.)')
    parser.add_argument('--num_nodes', type=int, default=None, help='Number of nodes for distributed training')
    parser.add_argument('--accumulate_grad_batches', type=int, default=None, help='Gradient accumulation steps')
    parser.add_argument('--sync_batchnorm', action='store_true', help='Enable synchronized batch normalization')
    
    return parser.parse_args()


def _format_devices_arg(value: str) -> str:
    """Hydra expects comma-separated lists to be bracketed; enforce that format."""
    value = value.strip()
    if not value:
        return value
    if ',' in value and not (value.startswith('[') and value.endswith(']')):
        value = value.replace(' ', '')
        value = f'[{value}]'
    return value


def build_trainer_overrides(args: argparse.Namespace) -> List[str]:
    """Translate ad-hoc CLI overrides into Hydra override strings."""
    overrides = []
    if args.devices:
        overrides.append(f"lightning.trainer.params.devices={_format_devices_arg(args.devices)}")
    if args.strategy:
        overrides.append(f"lightning.trainer.params.strategy={args.strategy}")
    if args.precision:
        overrides.append(f"lightning.trainer.params.precision={args.precision}")
    if args.num_nodes is not None:
        overrides.append(f"lightning.trainer.params.num_nodes={args.num_nodes}")
    if args.accumulate_grad_batches is not None:
        overrides.append(f"lightning.trainer.params.accumulate_grad_batches={args.accumulate_grad_batches}")
    if args.sync_batchnorm:
        overrides.append("lightning.trainer.params.sync_batchnorm=True")
    return overrides


def _load_and_update_config(config_root: Path, cfg_name: str, updates: ConfigDict) -> ConfigDict:
    """Load a YAML config and merge runtime overrides into it."""
    config_path = config_root / cfg_name
    config = load_config(str(config_path))
    config.update(updates)
    return config


def _sort_ready_signals(signals: List[ReadySignal]) -> List[ReadySignal]:
    return sorted(signals, key=lambda item: (item.round_id, item.worker_id))


def _buffer_sentinel_path(buffer_path: Path) -> Path:
    return buffer_path.with_suffix(buffer_path.suffix + '.used')


def _discover_done_round_targets(buffer_root: Path) -> Dict[int, int]:
    targets: Dict[int, int] = {}
    for done_file in buffer_root.glob(".sync_round_done_*.txt"):
        matched = SYNC_DONE_PATTERN.match(done_file.name)
        if not matched:
            continue
        content = done_file.read_text(encoding='utf-8').strip()
        if not content:
            continue
        try:
            targets[int(matched.group(1))] = int(content)
        except ValueError:
            continue
    return targets


def _discover_all_round_ready(buffer_root: Path) -> List[ReadySignal]:
    ready = []
    done_targets = _discover_done_round_targets(buffer_root)
    for marker_path in buffer_root.glob(".sync_ready_round_*_worker_*.txt"):
        matched = SYNC_READY_PATTERN.match(marker_path.name)
        if not matched:
            continue
        lines = marker_path.read_text(encoding='utf-8').splitlines()
        if not lines:
            continue

        round_id = int(matched.group(1))
        worker_id = int(matched.group(2))
        buffer_path = Path(lines[0].strip())
        if not buffer_path.is_absolute():
            buffer_path = (Path.cwd() / buffer_path).resolve()

        # Trainer restarts can leave stale ready markers after a successful finalize.
        # Prune them eagerly so they do not poison resumed accumulation.
        if not buffer_path.exists() or _buffer_sentinel_path(buffer_path).exists():
            marker_path.unlink(missing_ok=True)
            continue

        policy_version = None
        if len(lines) > 1 and lines[1].strip():
            policy_version = int(lines[1].strip())

        done_target_version = done_targets.get(round_id)
        if (
            policy_version is not None
            and done_target_version is not None
            and done_target_version > policy_version
        ):
            # This round has already been consumed by a successful training release.
            # If the ready marker survived a restart or partial cleanup, drop it here so
            # resumed trainers do not rewind to an already-processed round window.
            try:
                _buffer_sentinel_path(buffer_path).write_text('consumed\n', encoding='utf-8')
            except OSError:
                pass
            marker_path.unlink(missing_ok=True)
            continue

        ready.append(
            ReadySignal(
                round_id=round_id,
                worker_id=worker_id,
                marker_path=marker_path,
                buffer_path=buffer_path,
                policy_version=policy_version,
            )
        )

    return _sort_ready_signals(ready)


def _infer_next_round(buffer_root: Path) -> int:
    # Resume from the earliest ready round so partially accumulated batches can be rebuilt
    # after trainer restarts. Round-done files alone are not sufficient once we allow
    # collectors to advance multiple rounds before a training step.
    pending_rounds = [item.round_id for item in _discover_all_round_ready(buffer_root)]
    if pending_rounds:
        return min(pending_rounds)

    done_rounds = []
    for done_file in buffer_root.glob(".sync_round_done_*.txt"):
        matched = SYNC_DONE_PATTERN.match(done_file.name)
        if matched:
            done_rounds.append(int(matched.group(1)))
    return (max(done_rounds) + 1) if done_rounds else 0


def _round_done_file(buffer_root: Path, round_id: int) -> Path:
    return buffer_root / f".sync_round_done_{round_id}.txt"


def _discover_round_ready(buffer_root: Path, round_id: int) -> List[ReadySignal]:
    return [item for item in _discover_all_round_ready(buffer_root) if item.round_id == round_id]


def _discover_done_workers(buffer_root: Path) -> Dict[int, int]:
    workers: Dict[int, int] = {}
    for done_path in buffer_root.glob(".sync_worker_done_*.txt"):
        matched = SYNC_WORKER_DONE_PATTERN.match(done_path.name)
        if matched:
            worker_id = int(matched.group(1))
            effective_round = 0
            content = done_path.read_text(encoding='utf-8').strip()
            if content:
                try:
                    effective_round = int(content)
                except ValueError:
                    # Backward-compatible fallback for legacy "done" marker.
                    effective_round = 0
            workers[worker_id] = effective_round
    return workers


def _discover_new_buffers(buffer_root: Path, tracked_paths: Optional[Set[Path]] = None) -> List[Path]:
    """Return snapshot files not already represented by active ready markers."""
    tracked_paths = tracked_paths or set()
    pattern = re.compile(r"rollout_worker_(\d+)_snapshot_(\d+)\.pkl$")
    available = [
        buffer for buffer in buffer_root.glob('*.pkl')
        if buffer not in tracked_paths and not _buffer_sentinel_path(buffer).exists()
    ]

    def _sort_key(path: Path) -> Tuple[int, int, str]:
        matched = pattern.match(path.name)
        if not matched:
            return (10**9, 10**9, path.name)
        worker_id = int(matched.group(1))
        snapshot_id = int(matched.group(2))
        return (snapshot_id, worker_id, path.name)

    return sorted(available, key=_sort_key)


def _read_collectors_done_status(done_flag: Path) -> str:
    if not done_flag.exists():
        return ""
    status = done_flag.read_text(encoding='utf-8').strip().lower()
    return status or "success"


def _get_round_policy_version(round_ready: List[ReadySignal]) -> Optional[int]:
    policy_versions = {item.policy_version for item in round_ready if item.policy_version is not None}
    if len(policy_versions) > 1:
        raise RuntimeError(
            f"Round {round_ready[0].round_id} has mixed collector policy versions: {sorted(policy_versions)}"
        )
    return next(iter(policy_versions)) if policy_versions else None


def _get_batch_policy_version(ready_signals: List[ReadySignal]) -> Optional[int]:
    if not ready_signals:
        return None

    round_versions: Dict[int, Optional[int]] = {}
    grouped: Dict[int, List[ReadySignal]] = {}
    for item in ready_signals:
        grouped.setdefault(item.round_id, []).append(item)

    for round_id, signals in grouped.items():
        round_versions[round_id] = _get_round_policy_version(signals)

    batch_versions = {version for version in round_versions.values() if version is not None}
    if len(batch_versions) > 1:
        detail = ", ".join(
            f"round {round_id}->v{version if version is not None else 'unknown'}"
            for round_id, version in sorted(round_versions.items())
        )
        raise RuntimeError(f"Final batch mixes collector policy versions across rounds: {detail}")
    return next(iter(batch_versions)) if batch_versions else None


def _partition_ready_signals_by_policy_version(
    ready_signals: List[ReadySignal],
    preferred_version: Optional[int] = None,
) -> Tuple[List[ReadySignal], List[ReadySignal], Optional[int]]:
    if not ready_signals:
        return [], [], preferred_version

    by_version: Dict[Optional[int], List[ReadySignal]] = {}
    for item in ready_signals:
        by_version.setdefault(item.policy_version, []).append(item)

    target_version = preferred_version
    if target_version is None:
        known_versions = sorted(version for version in by_version if version is not None)
        if len(known_versions) == 1:
            target_version = known_versions[0]
        elif len(known_versions) > 1:
            # When collectors are done, the live tail should correspond to the newest
            # behavior policy. Older versions are treated as stale contamination.
            target_version = known_versions[-1]

    if target_version is None:
        return ready_signals, [], None

    kept = [item for item in ready_signals if item.policy_version == target_version]
    discarded = [item for item in ready_signals if item.policy_version != target_version]
    return kept, discarded, target_version


def _expected_ready_count(total_collectors: int, round_id: int, done_workers: Dict[int, int]) -> int:
    effective_done_workers = sum(1 for effective_round in done_workers.values() if effective_round <= round_id)
    return max(0, total_collectors - effective_done_workers)


def _write_round_done(buffer_root: Path, round_id: int, target_version: int) -> None:
    _round_done_file(buffer_root, round_id).write_text(f"{target_version}\n", encoding='utf-8')


def _build_final_batch(
    buffer_root: Path,
    pending_batch: PendingBatch,
    min_round: Optional[int] = None,
) -> Tuple[List[ReadySignal], List[Path]]:
    ready_by_marker: Dict[Path, ReadySignal] = {
        item.marker_path: item for item in pending_batch.ready_signals
    }
    for item in _discover_all_round_ready(buffer_root):
        if min_round is not None and item.round_id < min_round:
            continue
        ready_by_marker.setdefault(item.marker_path, item)

    final_ready = _sort_ready_signals(list(ready_by_marker.values()))
    tracked_paths = {item.buffer_path for item in final_ready}
    orphan_buffers = _discover_new_buffers(buffer_root, tracked_paths=tracked_paths)
    return final_ready, orphan_buffers


def _finalize_buffer(buffer_path: Path, delete_after_train: bool, logger: Logger) -> None:
    """Either delete a processed buffer or mark it via .used sentinel."""
    sentinel = _buffer_sentinel_path(buffer_path)
    try:
        if delete_after_train:
            buffer_path.unlink(missing_ok=True)
            if sentinel.exists():
                sentinel.unlink()
        else:
            sentinel.write_text('consumed\n', encoding='utf-8')
    except OSError as exc:
        logger.log(f"Failed to finalize buffer {buffer_path.name}: {exc}", color='red')


def _run_training_cycle(
    batch_files: List[Path],
    ego_config: ConfigDict,
    fine_tuner: FineTuner,
    logger: Logger,
    delete_after_train: bool,
) -> None:
    """Merge a batch of rollout buffers, train, and clean them up."""
    logger.log(
        f"Training on {len(batch_files)} buffer file(s): {[p.name for p in batch_files]}",
        color='green',
    )
    merged_buffer = EgoRolloutBuffer.merge_files([str(f) for f in batch_files], ego_config, logger)
    fine_tuner.set_buffer(merged_buffer, total_routes=merged_buffer.buffer_capacity)
    fine_tuner.train()
    for buffer_file in batch_files:
        _finalize_buffer(buffer_file, delete_after_train, logger)


def _discard_batch(
    ready_signals: List[ReadySignal],
    orphan_buffers: List[Path],
    delete_after_train: bool,
    logger: Logger,
) -> None:
    """Drop leftover buffers that should not trigger a final undersized update."""
    for item in ready_signals:
        item.marker_path.unlink(missing_ok=True)
        _finalize_buffer(item.buffer_path, delete_after_train, logger)
    for buffer_path in orphan_buffers:
        _finalize_buffer(buffer_path, delete_after_train, logger)


def _watch_and_train(
    buffer_root: Path,
    args: argparse.Namespace,
    ego_config: ConfigDict,
    fine_tuner: FineTuner,
    logger: Logger,
) -> None:
    """Watch synchronized collector rounds and keep training batches near a fixed quota."""
    delete_after_train = not args.keep_buffers
    training_quota = args.min_files
    pending_batch = PendingBatch()
    logger.log(f"Watching buffer root: {buffer_root}", color='green')
    done_flag = buffer_root / 'collectors_done.flag'
    sync_round = _infer_next_round(buffer_root)
    logger.log(f"Round barrier starts from round {sync_round}", color='green')
    while True:
        collectors_done = done_flag.exists()
        collectors_done_status = _read_collectors_done_status(done_flag) if collectors_done else ""
        done_workers = _discover_done_workers(buffer_root)
        round_ready = _discover_round_ready(buffer_root, sync_round)
        expected_ready = _expected_ready_count(training_quota, sync_round, done_workers)
        round_complete = bool(round_ready) and (expected_ready == 0 or len(round_ready) >= expected_ready)

        if round_complete:
            dropped_round_ready: List[ReadySignal] = []
            try:
                _get_round_policy_version(round_ready)
            except RuntimeError:
                round_ready, dropped_round_ready, selected_round_version = _partition_ready_signals_by_policy_version(
                    round_ready,
                    preferred_version=pending_batch.policy_version,
                )
                dropped_versions = sorted({
                    item.policy_version for item in dropped_round_ready if item.policy_version is not None
                })
                logger.log(
                    f"Round {sync_round} contains mixed collector policy versions; "
                    f"dropping {len(dropped_round_ready)} stale buffer(s) from "
                    f"policy version(s) {dropped_versions if dropped_versions else ['unknown']} "
                    f"and keeping policy v{selected_round_version if selected_round_version is not None else 'unknown'}.",
                    color='yellow',
                )
                for item in dropped_round_ready:
                    item.marker_path.unlink(missing_ok=True)
                    _finalize_buffer(item.buffer_path, delete_after_train, logger)
                if not round_ready:
                    sync_round += 1
                    continue

            if not pending_batch.contains_round(sync_round):
                try:
                    pending_batch.add_round(round_ready)
                except RuntimeError:
                    round_ready, dropped_round_ready, selected_round_version = _partition_ready_signals_by_policy_version(
                        round_ready,
                        preferred_version=pending_batch.policy_version,
                    )
                    dropped_versions = sorted({
                        item.policy_version for item in dropped_round_ready if item.policy_version is not None
                    })
                    logger.log(
                        f"Round {sync_round} does not match pending batch policy; "
                        f"dropping {len(dropped_round_ready)} buffer(s) from policy version(s) "
                        f"{dropped_versions if dropped_versions else ['unknown']} and keeping "
                        f"policy v{selected_round_version if selected_round_version is not None else 'unknown'}.",
                        color='yellow',
                    )
                    for item in dropped_round_ready:
                        item.marker_path.unlink(missing_ok=True)
                        _finalize_buffer(item.buffer_path, delete_after_train, logger)
                    if not round_ready:
                        sync_round += 1
                        continue
                    pending_batch.add_round(round_ready)
            collected_version = pending_batch.policy_version
            should_train = pending_batch.size >= training_quota

            if should_train:
                batch = [item.buffer_path for item in pending_batch.ready_signals]
                try:
                    logger.log(
                        "Triggering training with "
                        f"{pending_batch.size} buffer file(s) from round(s) {pending_batch.round_span} "
                        f"under policy v{collected_version if collected_version is not None else 'unknown'}.",
                        color='green',
                    )
                    _run_training_cycle(batch, ego_config, fine_tuner, logger, delete_after_train)
                    released_version = getattr(fine_tuner, "current_iteration", 0)
                    _write_round_done(buffer_root, sync_round, released_version)
                    logger.log(
                        f"Round {sync_round} released collectors to trainer policy version {released_version}.",
                        color='green',
                    )
                    for item in pending_batch.ready_signals:
                        item.marker_path.unlink(missing_ok=True)
                    pending_batch.clear()
                    sync_round += 1
                except Exception as exc:  # pylint: disable=broad-except
                    logger.log(f"Exception during training step: {exc}", color='red')
                    import traceback
                    traceback.print_exc()
                    time.sleep(args.scan_interval)
                continue

            continue_version = collected_version if collected_version is not None else getattr(fine_tuner, "current_iteration", 0)
            if not _round_done_file(buffer_root, sync_round).exists():
                # Let collectors continue on the same behavior policy, but keep ready markers
                # on disk until the eventual training step succeeds.
                _write_round_done(buffer_root, sync_round, continue_version)
            logger.log(
                f"Round {sync_round} accumulated {pending_batch.size}/{training_quota} buffer(s); "
                f"collectors continue on policy version {continue_version}.",
                color='green',
            )
            sync_round += 1
            continue

        if collectors_done:
            final_ready, orphan_buffers = _build_final_batch(
                buffer_root,
                pending_batch,
                min_round=sync_round,
            )
            if final_ready or orphan_buffers:
                dropped_ready: List[ReadySignal] = []
                final_policy_version = pending_batch.policy_version
                if final_ready:
                    try:
                        final_policy_version = _get_batch_policy_version(final_ready)
                    except RuntimeError:
                        final_ready, dropped_ready, final_policy_version = _partition_ready_signals_by_policy_version(
                            final_ready,
                            preferred_version=pending_batch.policy_version,
                        )
                        dropped_versions = sorted({
                            item.policy_version for item in dropped_ready if item.policy_version is not None
                        })
                        kept_rounds = sorted({item.round_id for item in final_ready})
                        logger.log(
                            "Collectors reported completion with mixed policy versions; "
                            f"dropping {len(dropped_ready)} stale buffer(s) from policy version(s) "
                            f"{dropped_versions if dropped_versions else ['unknown']} and keeping "
                            f"policy v{final_policy_version if final_policy_version is not None else 'unknown'} "
                            f"for round(s) {kept_rounds if kept_rounds else ['-']}.",
                            color='yellow',
                        )
                        for item in dropped_ready:
                            item.marker_path.unlink(missing_ok=True)
                            _finalize_buffer(item.buffer_path, delete_after_train, logger)
                batch = [item.buffer_path for item in final_ready]
                batch.extend(orphan_buffers)
                if len(batch) < training_quota:
                    logger.log(
                        "Collectors reported completion; discarding final undersized batch "
                        f"of {len(batch)} buffer file(s) "
                        f"(quota={training_quota}, status={collectors_done_status}, ready={len(final_ready)}, "
                        f"orphan={len(orphan_buffers)}, policy_v={final_policy_version if final_policy_version is not None else 'unknown'}).",
                        color='yellow',
                    )
                    _discard_batch(final_ready, orphan_buffers, delete_after_train, logger)
                    pending_batch.clear()
                    sync_round = _infer_next_round(buffer_root)
                    continue
                try:
                    logger.log(
                        "Collectors reported completion; flushing final "
                        f"{len(batch)} buffer file(s) "
                        f"(status={collectors_done_status}, ready={len(final_ready)}, orphan={len(orphan_buffers)}, "
                        f"policy_v={final_policy_version if final_policy_version is not None else 'unknown'}).",
                        color='yellow',
                    )
                    _run_training_cycle(batch, ego_config, fine_tuner, logger, delete_after_train)
                    for item in final_ready:
                        item.marker_path.unlink(missing_ok=True)
                    pending_batch.clear()
                    sync_round = _infer_next_round(buffer_root)
                    continue
                except Exception as exc:  # pylint: disable=broad-except
                    logger.log(f"Exception during final training step: {exc}", color='red')
                    import traceback
                    traceback.print_exc()
                    time.sleep(args.scan_interval)
                    continue

            if pending_batch.size > 0:
                pending_batch.clear()
            if expected_ready == 0 or collectors_done_status == "failed":
                logger.log(
                    f"Collectors finished and no pending buffers remain; exiting watcher (status={collectors_done_status or 'success'}).",
                    color='yellow',
                )
                break
            else:
                # Collectors are already done, so no new ready markers can appear.
                # If we still cannot discover trainable data here, waiting would deadlock.
                logger.log(
                    "Collectors finished but no trainable buffers/markers are discoverable; "
                    "forcing watcher exit to avoid infinite wait "
                    f"(round={sync_round}, expected_ready={expected_ready}, "
                    f"done_workers={done_workers}, status={collectors_done_status or 'success'}).",
                    color='yellow',
                )
                break

        time.sleep(args.scan_interval)


def _load_configs(args: argparse.Namespace, args_dict: ConfigDict) -> Tuple[ConfigDict, ConfigDict]:
    """Hydrate ego and CBV configs with runtime overrides, ensuring cross-links exist."""
    root_dir = Path(args.ROOT_DIR)
    ego_config = _load_and_update_config(root_dir / 'rift/ego/config', args.ego_cfg, args_dict)
    cbv_config = _load_and_update_config(root_dir / 'rift/cbv/planning/config', args.cbv_cfg, args_dict)
    ego_config['cbv_policy_name'] = cbv_config['policy_name']
    resolve_fine_tuner_spec(ego_config)
    return ego_config, cbv_config


def main() -> None:
    args = parse_args()
    args_dict = vars(args)
    args_dict['mode'] = 'train_ego'

    # Set random seed for reproducibility
    set_seed(args.seed)

    # load configurations
    ego_config, cbv_config = _load_configs(args, args_dict)

    # init the logger
    logger = Logger([args_dict, ego_config, cbv_config, {}, {}])
    logger.log(
        f"Initializing Offline Trainer for {ego_config['policy_name']} with {args.ego_fine_tuner} fine-tuner",
        color='green',
    )

    # build the fine-tuner
    trainer_overrides = build_trainer_overrides(args)
    fine_tuner = build_fine_tuner(ego_config, logger, extra_hydra_overrides=trainer_overrides)
    if fine_tuner is None:
        logger.log('No fine-tuner configured. Exiting...', color='red')
        return
    fine_tuner.load_model(resume=args.resume)

    # prepare buffer directory
    buffer_root = Path(args.buffer_root).expanduser().resolve()
    buffer_root.mkdir(parents=True, exist_ok=True)
    try:
        # start watching and training
        _watch_and_train(buffer_root, args, ego_config, fine_tuner, logger)
    except KeyboardInterrupt:
        logger.log('Received KeyboardInterrupt. Shutting down gracefully.', color='yellow')

if __name__ == "__main__":
    main()
