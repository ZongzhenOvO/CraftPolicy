#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : greedy_sampler.py
@Date    : 2025/06/30
'''

import torch
import torch.nn.functional as F

class GreedySampler:
    name: str = 'greedy'
    def __init__(self, num_scenario: int = 1, topk: int = 10, **kwargs):
        """
        Initialize the GreedySampler.
        This sampler selects the best trajectory based on the lowest cost.
        """
        self.num_scenario = num_scenario
        self.topk = topk

    def sample(self, candidate_trajectories: torch.Tensor, logits: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Sample the best trajectory based on the greedy approach.
        Args:
            candidate_trajectories: [n_ref, n_mode, T, C]
            logits: [n_ref, n_mode] 
        Returns:
            sampled_trajectory (torch.Tensor): [T, C]
            sampled_probability (torch.Tensor): The probability of the sampled trajectory
            sorted_candidate_trajectories (torch.Tensor): Sorted candidate trajectories based on probability
        """
        n_ref, n_mode, T, C = candidate_trajectories.shape
        flatten_trajectories = candidate_trajectories.reshape(-1, T, C)
        flatten_logits = logits.reshape(-1)

        k = min(self.topk, flatten_logits.numel())
        sorted_logits, sorted_idx = torch.topk(
            flatten_logits, k=k, largest=True, sorted=True
        )
        sorted_candidate_trajectories = flatten_trajectories.index_select(0, sorted_idx)  # [k, T, C]

        sorted_probability = F.softmax(sorted_logits, dim=0)          # [k]

        # sample the trajectory based on the highest probability
        sampled_idx         = 0
        sampled_trajectory  = sorted_candidate_trajectories[sampled_idx]   # [T, C]
        sampled_probability = sorted_probability[sampled_idx]

        flat_index = sorted_idx[sampled_idx]
        ref_index  = flat_index // n_mode
        mode_index = flat_index %  n_mode
        sampled_index = (ref_index.item(), mode_index.item())

        return sampled_trajectory, sampled_probability, sorted_candidate_trajectories, sampled_index