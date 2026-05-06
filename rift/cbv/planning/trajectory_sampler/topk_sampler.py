#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : topk_sampler.py
@Date    : 2025/06/30
'''

import torch
import torch.nn.functional as F
from torch.distributions import Categorical


class TopKSampler:
    name: str = 'topk'
    def __init__(self,num_scenario: int = 1, topk: int = 10, **kwargs):
        """
        Initialize the TopKSampler.
        This sampler selects the top-k trajectories based on the highest scores.
        """
        self.num_scenario = num_scenario
        self.topk = topk

    def sample(self, candidate_trajectories: torch.Tensor, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Sample the top-k trajectories based on the learning-based score.

        Args
        ----
            candidate_trajectories : torch.Tensor  # shape [n_ref, n_mode, T, C]
            logits.                : torch.Tensor  # shape [n_ref, n_mode]

        Returns
        -------
            sampled_trajectory            : torch.Tensor  # [T, C]
            sampled_probability           : torch.Tensor  # scalar
            sorted_candidate_trajectories : torch.Tensor  # [topk, T, C]
        """
        # Flatten the first two dims so each (ref, mode) pair is a single row
        n_ref, n_mode, T, C = candidate_trajectories.shape
        flatten_trajectories = candidate_trajectories.reshape(-1, T, C)   # [n_ref*n_mode, T, C]
        flatten_logits  = logits.reshape(-1)                    # [n_ref*n_mode]

        # Get indices of the largest `topk` logits (descending order)
        k = min(self.topk, flatten_logits.numel())
        sorted_logits, sorted_idx = torch.topk(
            flatten_logits, k=k, largest=True, sorted=True
        )  # both tensors size [k]

        sorted_candidate_trajectories = flatten_trajectories.index_select(0, sorted_idx)  # [k, T, C]

        # Normalize the top-k logits with softmax
        sorted_probability = F.softmax(sorted_logits, dim=0)          # [k]

        # Randomly sample one trajectory from the top-k set,
        # using the normalized probs as sampling weights
        dist = Categorical(probs=sorted_probability)
        sampled_idx = dist.sample().item()          # int ∈ [0, k-1]
        sampled_trajectory  = sorted_candidate_trajectories[sampled_idx]           # [T, C]
        sampled_probability = sorted_probability[sampled_idx]                      # scalar tensor

        flat_index = sorted_idx[sampled_idx]
        ref_index  = flat_index // n_mode
        mode_index = flat_index %  n_mode
        sampled_index = (ref_index.item(), mode_index.item())

        return sampled_trajectory, sampled_probability, sorted_candidate_trajectories, sampled_index



