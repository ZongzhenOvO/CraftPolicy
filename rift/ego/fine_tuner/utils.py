#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""Fine-tuner utilities shared across collection and offline training."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import re
import time
import torch

from mmcv.utils.checkpoint import load_checkpoint as mmcv_load_checkpoint


@dataclass(frozen=True)
class FineTunerSpec:
    """Resolved fine-tuner metadata extracted from the ego config."""

    name: str
    config: Dict
    override_params: Dict
    extra_ego_keys: List[str]


def parse_trainable_rules(rules):
    """rules: list[str], each 'prefix::name' or 'prefix::'."""
    pairs = []
    for s in rules or []:
        s = str(s).strip()
        if not s:
            continue
        prefix, _, name = s.partition("::")
        prefix, name = prefix.strip(), name.strip()
        if prefix:
            pairs.append((prefix, name))   # (required_prefix, optional_name_substring)
    return pairs


def resolve_fine_tuner_spec(config: Dict, logger=None) -> Optional[FineTunerSpec]:
    """Return the requested fine-tuner specification and mutate data_keys if needed."""
    ft_configs = config.get("fine_tuner") or {}
    ft_type = (config.get("ego_fine_tuner") or "").lower()
    if not ft_type or ft_type not in ft_configs:
        return None

    ft_cfg = ft_configs[ft_type] or {}
    extra_keys = ft_cfg.get("extra_ego_keys", []) or []
    override_params = ft_cfg.get("override_params", {}) or {}

    config.setdefault("data_keys", [])
    for key in extra_keys:
        if key not in config["data_keys"]:
            config["data_keys"].append(key)

    return FineTunerSpec(
        name=ft_type,
        config=ft_cfg,
        override_params=override_params,
        extra_ego_keys=extra_keys,
    )


def find_latest_checkpoint(model_dir: Path) -> Optional[Path]:
    """Return the checkpoint with the largest iteration id inside ``model_dir``."""
    if not model_dir or not model_dir.exists() or not model_dir.is_dir():
        return None

    pattern = re.compile(r"iteration=(\d+)")
    candidates = []
    for ckpt_path in model_dir.glob("*.ckpt"):
        match = pattern.search(ckpt_path.stem)
        iteration = int(match.group(1)) if match else -1
        candidates.append((iteration, ckpt_path))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def load_actor_weights_from_checkpoint(model, checkpoint_path, logger):
    """Load actor weights from either a Lightning ``.ckpt`` or MMCV ``.pth`` file."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint {checkpoint_path} does not exist")

    if checkpoint_path.suffix == ".ckpt":
        for attempt in range(3):
            try:
                ckpt = torch.load(checkpoint_path, map_location="cpu")
                break
            except RuntimeError as exc:
                err_msg = str(exc)
                transient = (
                    "PytorchStreamReader failed reading zip archive" in err_msg
                    or "failed finding central directory" in err_msg
                )
                if not transient or attempt == 2:
                    raise
                time.sleep(1.0)

        full_state = ckpt.get("state_dict", ckpt)
        # only take the actor weights
        actor_state = {
            key.replace("model.actor.", ""): value
            for key, value in full_state.items()
            if key.startswith("model.actor.")
        }
        if not actor_state:
            raise ValueError(f"No actor weights found inside {checkpoint_path}")
        missing, unexpected = model.load_state_dict(actor_state, strict=False)

        logger.log(
            f">> Loaded actor weights from {checkpoint_path.name} (missing={len(missing)}, unexpected={len(unexpected)})",
            color="yellow",
        )
    else:
        # NOTE: fine-tuning may add new modules (e.g. the planning mode head),
        # which are absent from the released checkpoints -> load non-strictly
        # and only report the mismatch.
        try:
            checkpoint = mmcv_load_checkpoint(
                None,
                checkpoint_path.as_posix(),
                map_location="cpu",
                strict=False,
                logger=None,
            )
        except Exception:  # pylint: disable=broad-except
            checkpoint = torch.load(checkpoint_path.as_posix(), map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(state_dict, dict):
            raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
        state_dict = {k: v for k, v in state_dict.items() if isinstance(v, torch.Tensor)}
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        logger.log(
            f">> Loaded pretrained weights from {checkpoint_path.name} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})",
            color="yellow",
        )


def resolve_module_device(module: Optional[torch.nn.Module], fallback: str = "cpu") -> torch.device:
    """Return the first parameter/buffer device for ``module`` or a fallback CPU device."""
    if module is None:
        return torch.device(fallback)

    for param in module.parameters(recurse=True):
        return param.device

    buffers = list(module.buffers())
    if buffers:
        return buffers[0].device

    return torch.device(fallback)
