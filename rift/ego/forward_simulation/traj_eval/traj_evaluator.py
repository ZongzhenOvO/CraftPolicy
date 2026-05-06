#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : forword_simulator.py
@Date    : 2025/02/18
'''

import torch

from typing import Dict, List
from omegaconf import DictConfig
from rift.ego.forward_simulation import FORWARD_SIMULATION_PARADIGMS
from rift.ego.forward_simulation.rollout_return import RETURN_MODELS
from rift.ego.forward_simulation.utils.utils import collate_advantage_info, move_dict_to_device



class TrajEvaluator:
    def __init__(
        self,
        sim_cfg: DictConfig,
        mad_to_std_scale: float = 1.4826,
        z_clip_min: float = -4.0,
        z_clip_max: float = 4.0,
        scale_floor = 1.0,
        eps: float = 1e-3,
    ) -> None:

        # init forward simulator
        self.forward_simulator = FORWARD_SIMULATION_PARADIGMS[sim_cfg.name](sim_cfg)

        # return model
        self.return_model = RETURN_MODELS[sim_cfg.reward_model](sim_cfg)

        self.group_norm_type = sim_cfg.group_norm_type

        # configurable magic numbers for robust z-score computation
        self.mad_to_std_scale = float(mad_to_std_scale)
        self.z_clip_min = float(z_clip_min)
        self.z_clip_max = float(z_clip_max)
        self.scale_floor = float(scale_floor)
        self.eps = float(eps)

    def _compute_group_advantage_robust(
        self,
        batch_rollout_return: torch.Tensor,
        batch_adv_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Robust group normalization: median + MAD based z-score."""
        returns_masked = batch_rollout_return.masked_fill(~batch_adv_mask, torch.nan)

        median = torch.nanmedian(returns_masked, dim=1, keepdim=True).values

        abs_dev = (returns_masked - median).abs()
        mad = torch.nanmedian(abs_dev, dim=1, keepdim=True).values

        scale = self.mad_to_std_scale * mad
        scale = scale.clamp(min=self.scale_floor) + self.eps

        z = (batch_rollout_return - median) / scale
        z = z.clamp(self.z_clip_min, self.z_clip_max)
        z = torch.nan_to_num(z, nan=0.0, posinf=self.z_clip_max, neginf=self.z_clip_min)
        return z.masked_fill(~batch_adv_mask, 0.0)

    def _compute_group_advantage_standard(
        self,
        batch_rollout_return: torch.Tensor,
        batch_adv_mask: torch.Tensor,
        min_std: float = 5.0,  # prevent extremely small std leading to large z-scores
    ) -> torch.Tensor:
        """Standard group normalization: mean + std based z-score."""
        valid_cnt = batch_adv_mask.sum(dim=1, keepdim=True).clamp(min=1)
        valid_returns = batch_rollout_return.masked_fill(~batch_adv_mask, 0.0)

        mean = valid_returns.sum(dim=1, keepdim=True) / valid_cnt
        diff = (batch_rollout_return - mean).masked_fill(~batch_adv_mask, 0.0)
        var = diff.pow(2).sum(dim=1, keepdim=True) / valid_cnt
        std = var.sqrt().clamp(min=min_std)

        batch_group_advantage = torch.zeros_like(batch_rollout_return)
        batch_group_advantage[batch_adv_mask] = ((batch_rollout_return - mean) / std)[batch_adv_mask]
        return batch_group_advantage

    def _normalize_group_advantage(
        self,
        batch_rollout_return: torch.Tensor,
        batch_adv_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.group_norm_type == "robust":
            return self._compute_group_advantage_robust(batch_rollout_return, batch_adv_mask)
        elif self.group_norm_type == "standard":
            return self._compute_group_advantage_standard(batch_rollout_return, batch_adv_mask)
        else:
            raise ValueError(f"Unsupported group_norm_type: {self.group_norm_type}")

    def set_device(self, device):
        target = torch.device(device)
        self.forward_simulator.to(target)
        self.return_model.to(target)

    def set_forward_simulator_model(self, model):
        """
        Set the model for the forward simulator.
        This is used to set the model for the forward simulator if it requires a model.
        """
        if self.forward_simulator.requires_model:
            self.forward_simulator.set_model(model)

    @torch.inference_mode()
    def get_group_advantage(self,
        batch_ego_status: List[Dict],                # [B]
        batch_trajectories: List[torch.Tensor],      # [B][G, T, 2]
        batch_logits: List[torch.Tensor],            # [B][G]
        batch_global_route: List[torch.Tensor],      # [B][r_len, 3]
        batch_ego_state: List[torch.Tensor],         # [B][8]
        batch_others_states: List[torch.Tensor],     # [B][N, 8]
        batch_others_actions: List[torch.Tensor],    # [B][N, 3]
        batch_map_polygons: List[Dict],              # [B]
        device = torch.device('cpu'),
        max_bg_per_chunk: int = 65536,
    ) -> Dict:
        """
        Compute the Group Advantage for the whole rollout buffer.
        Dynamically chunks along B when B * G is large to control memory.
        """
        self.set_device(device)

        total_B = len(batch_ego_status)
        group_size = batch_trajectories[0].shape[0] if total_B > 0 else 0
        chunk_B = max(1, max_bg_per_chunk // max(group_size, 1))

        if chunk_B >= total_B:
            return self._compute_group_advantage_chunk(
                batch_ego_status,
                batch_trajectories,
                batch_logits,
                batch_global_route,
                batch_ego_state,
                batch_others_states,
                batch_others_actions,
                batch_map_polygons,
                device,
            )

        ego_group_returns: List[torch.Tensor] = []
        ego_group_advantage: List[torch.Tensor] = []
        ego_group_valid_mask: List[torch.Tensor] = []

        for start in range(0, total_B, chunk_B):
            end = min(total_B, start + chunk_B)
            chunk_result = self._compute_group_advantage_chunk(
                batch_ego_status[start:end],
                batch_trajectories[start:end],
                batch_logits[start:end],
                batch_global_route[start:end],
                batch_ego_state[start:end],
                batch_others_states[start:end],
                batch_others_actions[start:end],
                batch_map_polygons[start:end],
                device,
            )

            ego_group_returns.extend(chunk_result["ego_group_return"])
            ego_group_advantage.extend(chunk_result["ego_group_advantage"])
            ego_group_valid_mask.extend(chunk_result["ego_group_valid_mask"])

        return {
            "ego_group_return": ego_group_returns,         # [B][valid_G]
            "ego_group_advantage": ego_group_advantage,    # [B][valid_G]
            "ego_group_valid_mask": ego_group_valid_mask,  # [B][Valid_G]
        }

    def _compute_group_advantage_chunk(self,
        batch_ego_status: List[Dict],
        batch_trajectories: List[torch.Tensor],
        batch_logits: List[torch.Tensor],
        batch_global_route: List[torch.Tensor],
        batch_ego_state: List[torch.Tensor],
        batch_others_states: List[torch.Tensor],
        batch_others_actions: List[torch.Tensor],
        batch_map_polygons: List[Dict],
        device: torch.device,
    ) -> Dict:
        """Compute group advantage for a chunk along B."""
        batch_data, batch_mask = collate_advantage_info(
            batch_ego_status,
            batch_trajectories,
            batch_logits,
            batch_global_route,
            batch_ego_state,
            batch_others_states,
            batch_others_actions,
            batch_map_polygons,
        )
        batch_data = move_dict_to_device(batch_data, device)
        batch_mask = move_dict_to_device(batch_mask, device)

        # Forward simulation
        batch_rollout = self.forward_simulator.rollout(batch_data, batch_mask)

        # Compute rollout return
        batch_rollout_return = self.return_model.compute_batch_return(batch_data, batch_mask, batch_rollout)

        # group Advantage valid mask
        B, G = batch_rollout_return.shape
        batch_adv_mask = batch_mask["traj"][..., 0].reshape(B, G)  # [B, G]

        # group normalization (default: standard mean/std)
        batch_group_advantage = self._normalize_group_advantage(batch_rollout_return, batch_adv_mask)

        ego_group_returns = [
            batch_rollout_return[b, batch_adv_mask[b]].detach().cpu()   # shape: (valid_G,)
            for b in range(B)
        ]

        ego_group_advantage = [
            batch_group_advantage[b, batch_adv_mask[b]].detach().cpu()   # 1-D tensor of valid G
            for b in range(B)
        ]

        ego_group_valid_mask = [
            torch.ones_like(adv, dtype=torch.bool)                # shape == valid G of that b
            for adv in ego_group_advantage
        ]
        
        return {
            "ego_group_return": ego_group_returns,         # [B][valid_G]
            "ego_group_advantage": ego_group_advantage,    # [B][valid_G]
            "ego_group_valid_mask": ego_group_valid_mask,  # [B][Valid_G]
        } 

