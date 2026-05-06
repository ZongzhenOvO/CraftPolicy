#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""Utilities for storing and restoring compressed multi-view features."""
from __future__ import annotations

import copy
from typing import Any, Dict, Iterable, Sequence

import cv2
import numpy as np

COMPRESSION_FLAG = "__compressed__"
COMPRESSION_VERSION = 1


def pack_feature_for_storage(
    results: Dict[str, Any],
    encoded_images: Sequence[bytes],
    camera_order: Sequence[str],
    compression_meta: Dict[str, Any] | None = None,
    postprocess: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Pack model-ready inputs (pre-pipeline) with JPEG-compressed images.

    Args:
        results: Dictionary produced before ``inference_only_pipeline`` runs. Must contain
            an ``"img"`` entry with per-camera numpy arrays.
        encoded_images: JPEG-compressed bytes aligned with ``camera_order``.
        camera_order: Ordered camera ids, matching both ``results['img']`` and ``encoded_images``.
        compression_meta: Optional metadata (e.g., quality) persisted alongside payload.
    """
    if len(encoded_images) != len(camera_order):
        raise ValueError("encoded_images and camera_order must have the same length")

    payload: Dict[str, Any] = {
        COMPRESSION_FLAG: True,
        "version": COMPRESSION_VERSION,
        "camera_order": list(camera_order),
        "images": [bytes(buf) for buf in encoded_images],
        "compression": compression_meta.copy() if compression_meta else {},
        "postprocess": postprocess.copy() if postprocess else {},
        "data": {},
    }

    for key, value in results.items():
        if key == "img":
            continue
        payload["data"][key] = copy.deepcopy(value)

    return payload


def is_compressed_feature(feature: Dict[str, Any] | None) -> bool:
    return bool(isinstance(feature, dict) and feature.get(COMPRESSION_FLAG))


def unpack_feature_from_storage(feature: Dict[str, Any]) -> Dict[str, Any]:
    """Decode packed payload back to the dict expected by MMCV pipelines."""
    if not is_compressed_feature(feature):
        raise ValueError("Feature payload is not compressed")

    data_copy = {key: copy.deepcopy(value) for key, value in feature["data"].items()}
    postprocess = feature.get("postprocess", {})
    decoded_imgs = []
    for encoded_bytes in feature["images"]:
        buffer = np.frombuffer(encoded_bytes, dtype=np.uint8)
        img = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode compressed image payload")
        if postprocess.get("swap_rb"):
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        decoded_imgs.append(img)

    data_copy["img"] = decoded_imgs
    return data_copy
