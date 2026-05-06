#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""Utilities to materialize compressed features back into MMCV inputs."""
from __future__ import annotations
import torch

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Sequence

from mmcv import Config
from mmcv.datasets.pipelines import Compose
from mmcv.parallel.collate import collate as mm_collate_to_batch_form

from rift.ego.b2d.utils.compressed_feature import (
    unpack_feature_from_storage,
)
from rift.ego.b2d.utils.infer_feature_codec import (
    unpack_infer_feature_from_storage,
)


class BaseFeatureDecoder:
    """Base feature decoder with pluggable batching behavior."""

    def decode(self, feature: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def decode_many(
        self,
        features: Sequence[Dict[str, Any]],
        max_workers: int = 4,
    ) -> List[Dict[str, Any]]:
        """Decode multiple features, optionally in parallel."""
        if not features:
            return []
        if max_workers <= 1 or len(features) == 1:
            return [self.decode(feature) for feature in features]
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            return list(executor.map(self.decode, features))

    def collate_decoded_features(
        self,
        decoded_features: List[Dict[str, Any]],
        samples_per_gpu: int,
    ) -> Dict[str, Any]:
        return mm_collate_to_batch_form(decoded_features, samples_per_gpu=samples_per_gpu)


class CompressedFeatureDecoder(BaseFeatureDecoder):
    """Decode packed feature payloads with the original MMCV pipeline."""

    def __init__(self, mm_config_path: str) -> None:
        # inin pipeline
        cfg = Config.fromfile(mm_config_path)
        stages = [
            stage
            for stage in cfg.inference_only_pipeline
            if stage['type'] not in ('LoadMultiViewImageFromFiles', 'LoadMultiViewImageFromFilesInCeph')
        ]
        self._pipeline = Compose(stages)

    def decode(self, feature: Dict[str, Any]) -> Dict[str, Any]:
        """Return a feature dict ready for batching."""

        # unpack the bytes back to raw inputs
        raw_inputs = unpack_feature_from_storage(feature)
        # process with the original pipeline
        processed = self._pipeline(raw_inputs)

        return processed


class MindDriveInferFeatureDecoder(BaseFeatureDecoder):
    """Decode MindDrive infer-feature payloads for forward_fine_tuning."""

    def __init__(self, mm_config_path: str) -> None:
        self.mm_config_path = mm_config_path

    def decode(self, feature: Dict[str, Any]) -> Dict[str, Any]:
        infer_feature = unpack_infer_feature_from_storage(feature)
        return infer_feature

    def decode_many(
        self,
        features: Sequence[Dict[str, Any]],
        max_workers: int = 4,
    ) -> List[Dict[str, Any]]:
        # MindDrive infer_feature unpacking is already lightweight after removing
        # extra deep clones. Keeping it single-threaded avoids transient memory
        # spikes from per-batch thread pools without affecting other decoders.
        return [self.decode(feature) for feature in features]

    def collate_decoded_features(
        self,
        decoded_features: List[Dict[str, Any]],
        samples_per_gpu: int,
    ) -> Dict[str, Any]:
        if not decoded_features:
            raise ValueError("decoded_features must not be empty")

        inputs_embeds = [sample["inputs_embeds"] for sample in decoded_features]
        new_input_ids = [sample["new_input_ids"] for sample in decoded_features]

        if not all(torch.is_tensor(item) for item in inputs_embeds):
            raise ValueError("MindDrive infer feature 'inputs_embeds' must be torch tensors")
        if not all(torch.is_tensor(item) for item in new_input_ids):
            raise ValueError("MindDrive infer feature 'new_input_ids' must be torch tensors")

        inputs_embeds = [item.squeeze(0) if item.ndim >= 3 and item.shape[0] == 1 else item for item in inputs_embeds]
        new_input_ids = [item.squeeze(0) if item.ndim >= 2 and item.shape[0] == 1 else item for item in new_input_ids]

        return {
            "inputs_embeds": torch.stack(inputs_embeds, dim=0),
            "new_input_ids": torch.stack(new_input_ids, dim=0),
        }


def build_feature_decoder(
    decoder_type: str,
    mm_config_path: str | None,
) -> BaseFeatureDecoder:
    """Build a feature decoder by type.

    Supported decoder_type:
    - compressed_image: original image-based compressed payload
    - minddrive_infer_feature: MindDrive infer_feature payload
    """
    if decoder_type == "compressed_image":
        if not mm_config_path:
            raise ValueError("mm_config_path is required for compressed_image decoder")
        return CompressedFeatureDecoder(mm_config_path)
    if decoder_type == "minddrive_infer_feature":
        if not mm_config_path:
            raise ValueError("mm_config_path is required for minddrive_infer_feature decoder")
        return MindDriveInferFeatureDecoder(mm_config_path)

    raise ValueError(f"Unsupported feature decoder type: {decoder_type}")
