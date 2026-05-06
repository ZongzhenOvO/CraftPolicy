#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""Utilities for storing and restoring MindDrive infer-feature payloads."""
from __future__ import annotations

import copy
from typing import Any, Dict

import torch

INFER_FEATURE_FLAG = "__minddrive_infer_feature__"
INFER_FEATURE_VERSION = 1


def _to_cpu_detached(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _to_cpu_detached(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu_detached(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu_detached(item) for item in value)
    return copy.deepcopy(value)


def pack_infer_feature_for_storage(
    infer_feature: Dict[str, Any],
    meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Pack MindDrive infer feature into a storage-friendly payload."""
    if not isinstance(infer_feature, dict):
        raise ValueError("infer_feature must be a dict")

    if "inputs_embeds" not in infer_feature or "new_input_ids" not in infer_feature:
        raise ValueError("infer_feature must contain 'inputs_embeds' and 'new_input_ids'")

    payload = {
        INFER_FEATURE_FLAG: True,
        "version": INFER_FEATURE_VERSION,
        "meta": copy.deepcopy(meta) if meta else {},
        "data": _to_cpu_detached(infer_feature),
    }
    return payload


def is_infer_feature_payload(feature: Dict[str, Any] | None) -> bool:
    return bool(isinstance(feature, dict) and feature.get(INFER_FEATURE_FLAG))


def unpack_infer_feature_from_storage(feature: Dict[str, Any]) -> Dict[str, Any]:
    """Unpack MindDrive infer feature payload.

    Supports wrapped payloads, legacy plain infer-feature dicts,
    and legacy bundle payloads that contain key ``infer_feature``.
    """
    if is_infer_feature_payload(feature):
        # Packed payloads are already detached CPU tensors created by
        # pack_infer_feature_for_storage(). Returning them as-is avoids an
        # additional deep clone on every training batch decode.
        return feature["data"]

    if isinstance(feature, dict) and "inputs_embeds" in feature and "new_input_ids" in feature:
        return _to_cpu_detached(feature)

    if isinstance(feature, dict) and "infer_feature" in feature:
        return unpack_infer_feature_from_storage(feature["infer_feature"])

    raise ValueError("Feature payload is not a valid MindDrive infer feature")
