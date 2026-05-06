#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : datamodule.py
@Date    : 2024/12/15
'''
import torch
from typing import Dict, List, Optional
from omegaconf import DictConfig
from lightning import LightningDataModule
from lightning.pytorch.utilities.types import EVAL_DATALOADERS, TRAIN_DATALOADERS
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence

from rift.ego.forward_simulation.traj_eval.traj_evaluator import TrajEvaluator
from rift.ego.fine_tuner.utils import resolve_module_device
from rift.gym_carla.buffer.ego_rollout_buffer import EgoRolloutBuffer
from rift.ego.fine_tuner.feature_decoder import BaseFeatureDecoder, build_feature_decoder


class SoftAlignCollate:
    """Wrapper class that collates together multiple samples into a batch."""

    def __init__(self, feature_decoder: BaseFeatureDecoder, decode_workers: int) -> None:
        self._feature_decoder = feature_decoder
        self._decode_workers = decode_workers

    def _decode_cur_features(self, batch: List[Dict]) -> None:
        features = [sample["ego_obs"]["feature"] for sample in batch]

        decoded_feature = self._feature_decoder.decode_many(
            features,
            max_workers=self._decode_workers,
        )
        return decoded_feature

    def __call__(
        self, batch: List[Dict]
    ) -> Dict:
        """
        Collate list of [dict] into batch
        :param batch: list of dict to be batched
        :return data already batched
        """
        bs = len(batch)
        assert bs > 0, "Batch size has to be greater than 0!"
        # extract ego data dict
        ego_cur_feature = self._decode_cur_features(batch)
        ego_group_return = pad_sequence([ego_data_dict['ego_group_return'] for ego_data_dict in batch], batch_first=True)
        ego_group_advantage = pad_sequence([ego_data_dict['ego_group_advantage'] for ego_data_dict in batch], batch_first=True)
        ego_group_valid_mask = pad_sequence([ego_data_dict['ego_group_valid_mask'] for ego_data_dict in batch], batch_first=True)
        ego_group_logits = pad_sequence([ego_data_dict['ego_group_logits'] for ego_data_dict in batch], batch_first=True)
        ego_actions_mode = torch.stack([ego_data_dict['ego_action_mode'] for ego_data_dict in batch], dim=0)

        # collate ego data
        output = {
            'ego_batch_cur_feature': self._feature_decoder.collate_decoded_features(ego_cur_feature, samples_per_gpu=bs),
            'ego_batch_group_return': ego_group_return,          # [bs, G]
            'ego_batch_group_advantage': ego_group_advantage,    # [bs, G]
            'ego_batch_group_valid_mask': ego_group_valid_mask,  # [bs, G]
            'ego_batch_group_logits': ego_group_logits,          # [bs, G]
            'ego_batch_action_mode': ego_actions_mode,           # [bs, 2]
        }

        return output


class SoftAlignDataset(Dataset):
    def __init__(self, cfg: DictConfig, buffer: EgoRolloutBuffer):
        self.buffer = buffer
        self.cfg = cfg
        self.data = {}

    def __len__(self):
        return len(self.buffer)

    def __getitem__(self, idx):
        return self.buffer.sample(idx)


class SoftAlignDataModule(LightningDataModule):
    def __init__(self,cfg: DictConfig, buffer: EgoRolloutBuffer):
        super().__init__()
        self.buffer = buffer
        self.cfg = cfg

        # init the trajectory evaluator
        self.trajectory_evaluator = TrajEvaluator(cfg.fwd_sim)

        self.train_batch_size = cfg.train_batch_size
        self.val_batch_size = cfg.val_batch_size
        self.shuffle = cfg.shuffle
        self.num_workers = cfg.num_workers
        self.pin_memory = cfg.pin_memory
        self.persistent_workers = cfg.persistent_workers
        self.train_dataset = None
        # initialize feature decoder
        self.feature_decoder = build_feature_decoder(cfg.feature_decoder_type, cfg.mm_config_path)
        self._collate_fn = SoftAlignCollate(self.feature_decoder, cfg.decode_workers)

    def setup(self, stage: Optional[str] = None):
        assert self.buffer.buffer_full, 'The buffer should be full before training'

        # init the Dataset
        all_dataset = SoftAlignDataset(self.cfg, self.buffer)

        if stage == 'fit' or stage is None:
            self.train_dataset = all_dataset
        else:
            raise ValueError(f'CloseLoop fine-tuning currently only support ["fit"], got ${stage}.')

    def preprocess_buffer(self, model: torch.nn.Module):
        model_device = resolve_module_device(model)
        # input data for e2e model inference
        observations = self.buffer.get_key_data('ego_obs')
        adv_info_list = [obs['adv_info'] for obs in observations]

        self.buffer.add_extra_data({
            'ego_group_logits': [info['logits'] for info in adv_info_list]
        })

        # process the advantage info
        group_advantage_info = self.trajectory_evaluator.get_group_advantage(
            batch_ego_status=[obs['ego_status'] for obs in observations],
            batch_trajectories=[info['trajectories'] for info in adv_info_list],
            batch_logits=[info['logits'] for info in adv_info_list],
            batch_global_route=[info['global_route'] for info in adv_info_list],
            batch_ego_state=[info['ego_state'] for info in adv_info_list],
            batch_others_states=[info['others_states'] for info in adv_info_list],
            batch_others_actions=[info['others_actions'] for info in adv_info_list],
            batch_map_polygons=[info['map_polygons'] for info in adv_info_list],
            device=model_device
        )

        self.buffer.add_extra_data(group_advantage_info)

    def train_dataloader(self) -> TRAIN_DATALOADERS:
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=self.shuffle,
            collate_fn=self._collate_fn,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
            drop_last=True,
        )
    
    def val_dataloader(self) -> EVAL_DATALOADERS:
        return None
