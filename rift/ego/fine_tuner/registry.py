from __future__ import annotations
from typing import Dict, List, Optional, Type
from importlib import import_module

from .base_finetuner import FineTuner
from .utils import resolve_fine_tuner_spec

_REGISTRY: Dict[str, Type[FineTuner]] = {}
_MODULE_PATHS: Dict[str, str] = {
    "ppo": "rift.ego.fine_tuner.ppo.ppo_finetuner",
    "reinforce_plus": "rift.ego.fine_tuner.reinforce_plus.reinforce_plus_finetuner",
    "craft": "rift.ego.fine_tuner.craft.craft_finetuner",
    "rift": "rift.ego.fine_tuner.rift.rift_finetuner",
    "grpo": "rift.ego.fine_tuner.grpo.grpo_finetuner",
    "soft_align": "rift.ego.fine_tuner.soft_align.soft_align_finetuner",
}

def register_fine_tuner(name: str):
    """Decorator to register a fine-tuner implementation by name."""
    def deco(cls):
        _REGISTRY[name.lower()] = cls
        return cls
    return deco

def build_fine_tuner(
    config: Dict,
    logger,
    extra_hydra_overrides: List[str] = [],
) -> FineTuner | None:
    """
    Expected config shape:
      fine_tuner:
        type: ppo
        ... other impl-specific params ...
    """
    spec = resolve_fine_tuner_spec(config, logger)
    if not spec:
        logger.log(
            ">> No fine-tuner spec present in ego config; skipping training.",
            color="yellow",
        )
        return None

    name = spec.name.lower()

    if name not in _REGISTRY and name in _MODULE_PATHS:
        # lazily import to trigger decorator registration
        import_module(_MODULE_PATHS[name])

    if name not in _REGISTRY:
        logger.log(
            f">> Fine-tuner '{spec.name}' is not registered; available={list(_REGISTRY)}",
            color="red",
        )
        return None

    return _REGISTRY[name](
        config,
        spec.config,
        logger,
        extra_hydra_overrides=extra_hydra_overrides,
    )
