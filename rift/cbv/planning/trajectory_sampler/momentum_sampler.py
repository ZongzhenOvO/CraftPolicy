#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : momentum_sampler.py
@Date    : 2025/06/30
'''
import torch
from typing import List

from rift.util.nuplan_state_utils import CarlaAgentState

class MomentumSampler:
    name: str = 'momentum'
    def __init__(self,
        num_scenario: int = 1,
        momentum_weight: float = 0.3,
        momentum_sigma: float=5.0,
        **kwargs
    ):
        """
        Initialize the MomentumSampler.
        This sampler selects the trajectory based on a momentum factor.
        """
        self.num_scenario = num_scenario
        self.prev_traj: List[CarlaAgentState] = {env_id: None for env_id in range(num_scenario)}
        self.prev_state: List[CarlaAgentState] = {env_id: None for env_id in range(num_scenario)}
        self.prev_m_idx: List[int] = {env_id: None for env_id in range(num_scenario)}
        self.mom_weight = momentum_weight
        self.mom_sigma = momentum_sigma

    def _rotmat(self, theta: torch.Tensor) -> torch.Tensor:
        """ 
        Generate a rotation matrix for a given angle theta.
        """
        c, s = torch.cos(theta), torch.sin(theta)
        return torch.stack((torch.stack((c, s), -1),
                            torch.stack((-s,  c), -1)), -2)

    def _calculate_trajectory_simularity(self,
        trajectories: torch.Tensor,  # [n_ref, n_mode, T, C]
        CBV_state: CarlaAgentState,  # CarlaAgentState of the current CBV
        env_id: int
    ) -> torch.Tensor:  # [n_ref, n_mode]
        """
        Calculate the similarity between the previous trajectory and the current candidate trajectories.
        """
        prev_traj = self.prev_traj[env_id]  # [T, C]
        prev_state = self.prev_state[env_id]  # CarlaAgentState
        dtype, device = trajectories.dtype, trajectories.device
        if prev_traj is None or prev_state is None:
            return None
        
        # prev local to global
        prev_pos = torch.tensor(prev_state.center.array, device=device, dtype=dtype)  # [x, y]
        prev_yaw = torch.tensor(prev_state.center.heading, device=device, dtype=dtype)  # scalar
        R_prev = self._rotmat(prev_yaw)  # [2, 2]
        prev_xy_glb = (prev_traj[:, :2] @ R_prev) + prev_pos  # [T, 2]

        # global to current local
        cur_pos = torch.tensor(CBV_state.center.array, device=device, dtype=dtype)  # [x, y]
        cur_yaw = torch.tensor(CBV_state.center.heading, device=device, dtype=dtype)  # scalar
        R_cur = self._rotmat(cur_yaw)  # [2, 2]
        prev_xy_cur = (prev_xy_glb - cur_pos) @ R_cur  # [T, 2]

        # find closest point
        dists = prev_xy_cur.norm(dim=-1)  # [T]
        idx_start = int(torch.argmin(dists).item())  # index of the closest point

        # cut the prev traj
        prev_xy_cut = prev_xy_cur[idx_start:]  # [T', 2]
        horizon = prev_xy_cut.shape[0]  # T'

        if horizon == 0:
            return None
        
        # cut the candidate trajectories
        cand_xy_cut = trajectories[:, :, :horizon, :2]  # [n_ref, n_mode, T', 2]

        # calculate the distance
        prev_exp = prev_xy_cut.unsqueeze(0).unsqueeze(0)  # [1, 1, T', 2]
        diff = cand_xy_cut - prev_exp  # [n_ref, n_mode, T', 2]
        traj_diff = diff.norm(dim=-1).mean(dim=-1)  # [n_ref, n_mode]

        return traj_diff  # [n_ref, n_mode]

    def _get_mom_intensity(self, mode_idx: torch.Tensor, n_mode: int, env_id) -> float:
        """
        Get the current mode weight based on the mode index.
        """
        mode_idx = int(mode_idx.item())
        prev_m_idx = self.prev_m_idx[env_id]  # int, previous mode index

        m_idx_diff = abs(mode_idx - prev_m_idx)  # absolute difference

        # linear mapping from mode index to weight (0 ~ 1)
        cur_mode_weight = 1 - m_idx_diff / (n_mode - 1)
        return cur_mode_weight

    def unravel_index(self, indices: torch.Tensor, shape):
        orig_shape = list(shape)
        indices = indices.long()
        coords = []
        for dim in reversed(orig_shape):
            coords.append(indices % dim)
            indices = indices // dim
        return tuple(reversed(coords))

    def sample(self,
        candidate_trajectories: torch.Tensor,   # [n_ref, n_mode, T, C]
        logits: torch.Tensor,      # [n_ref, n_mode]
        CBV_state: CarlaAgentState,
        env_id: int = 0  # Environment ID for the scenario
    ):
        """
        Sample the trajectory based on the momentum factor.

        Returns
        -------
        sampled_trajectory            : torch.Tensor  # [T, C]
        sampled_probability           : torch.Tensor  # scalar
        sorted_candidate_trajectories : torch.Tensor  # [n_ref*n_mode, T, C]
        """
        n_ref, n_mode, T, C = candidate_trajectories.shape

        # 1) logits to probability
        flatten_logits = logits.reshape(-1)  # [n_ref*n_mode]
        flat_prob   = torch.softmax(flatten_logits, dim=0)  # Normalized probability [n_ref*n_mode]
        probability = flat_prob.reshape_as(logits)          # [n_ref,n_mode]
        
        # 2) Determine the current best (highest prob) to set
        flat_best = probability.argmax()
        ref_idx, mode_idx = self.unravel_index(flat_best, probability.shape)

        # 3) calculate momentum score based on trajectory difference and mode index
        traj_diff = self._calculate_trajectory_simularity(candidate_trajectories, CBV_state, env_id)
        if traj_diff is None:
            mom_score = torch.zeros_like(probability, device=probability.device, dtype=probability.dtype)
        else:
            # map from the trajectory difference to a diff score (0 ~ 1)
            diff_score = torch.exp(-traj_diff / self.mom_sigma)  # [n_ref, n_mode]
            # get the current mode weight based on the mode index (0 ~ 1)
            mom_intensity = self._get_mom_intensity(mode_idx, n_mode, env_id)
            # normalize the momentum score
            diff_score = diff_score / diff_score.max()
            # get momentum score based on the current momentum intensity and diff score
            mom_score = mom_intensity * diff_score  # (0 ~ 1) * (0 ~ 1) = (0 ~ 1)

        # 4) Momentum-aware probability
        combined_prob   = (1 - self.mom_weight) * probability + self.mom_weight * mom_score

        # 5) Select best trajectory after adjustment
        best_flat          = combined_prob.argmax()
        best_ref, best_mode = self.unravel_index(best_flat, combined_prob.shape)

        sampled_trajectory = candidate_trajectories[best_ref, best_mode].clone()  # [T, C]
        sampled_probability = probability[best_ref, best_mode]  # raw probability

        # 6) update the previous trajectory for momentum
        self.prev_traj[env_id] = sampled_trajectory.clone()
        self.prev_state[env_id] = CBV_state
        self.prev_m_idx[env_id] = int(best_mode.item())

        # 7) Sort all candidates by combined prob (descending)
        sorted_prob = torch.argsort(combined_prob.reshape(-1), descending=True)
        sorted_candidate_trajectories = candidate_trajectories.reshape(-1, T, C)\
                                             .index_select(0, sorted_prob)
        
        ref_index = best_ref.item()
        mode_index = best_mode.item()
        sampled_index = (ref_index, mode_index)

        return sampled_trajectory, sampled_probability, sorted_candidate_trajectories, sampled_index

