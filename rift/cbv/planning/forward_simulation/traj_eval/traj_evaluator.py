#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : forword_simulator.py
@Date    : 2025/02/18
'''

import torch

from typing import Dict, List
from omegaconf import DictConfig

from rift.cbv.planning.forward_simulation import FORWARD_SIMULATION_PARADIGMS

from rift.cbv.planning.forward_simulation.traj_eval.collision_check import get_collision_matrix
from rift.cbv.planning.forward_simulation.traj_eval.off_road_check import get_off_road_matrix
from rift.cbv.planning.forward_simulation.traj_eval.ref_line_check import get_ref_line_info
from rift.cbv.planning.forward_simulation.utils.utils import collate_advantage_info
from rift.gym_carla.reward.reward_model import REWARD_MODELS
from rift.util.torch_util import get_device_name



class TrajEvaluator:
    def __init__(self, sim_cfg: DictConfig) -> None:

        # init forward simulator
        self.forward_simulator = FORWARD_SIMULATION_PARADIGMS[sim_cfg.name](sim_cfg)

        # reward model
        self.reward_model = REWARD_MODELS[sim_cfg.reward_model]()
        self.reward_model.to(get_device_name())

    def set_forward_simulator_model(self, model):
        """
        Set the model for the forward simulator.
        This is used to set the model for the forward simulator if it requires a model.
        """
        if self.forward_simulator.requires_model:
            self.forward_simulator.set_model(model)

    def get_rollout_return(self,
        delta_dis: torch.Tensor,           # [B, G, T]
        delta_angle: torch.Tensor,         # [B, G, T]
        data_rollout: Dict,
        collision_matrix: torch.Tensor,    # [B, G, T]
        off_road_matrix: torch.Tensor,     # [B, G, T]
        gamma=0.98
    ):
        """
        Fully vectorised replacement for the nested-loop implementation.
        Operates entirely on tensors (CPU or CUDA) with no Python loops.
        Parameters
        ----------
        delta_dis : torch.Tensor
            Signed lateral distance (+ left, - right) w.r.t. the ref-line tangent.
            Shape [B, G, T].
        delta_angle : torch.Tensor
            Heading error (candidate - ref-line) wrapped into (–π, π].
            Shape [B, G, T].
        data_rollout : Dict
            Batch rollout data containing speed, acceleration, angular velocity, and angular acceleration.
        collision_matrix : torch.Tensor
            Collision matrix indicating whether the center vehicle collides with any other vehicle
            at any time-step t in the rollout. Shape [B, G, T].
        off_road_matrix : torch.Tensor
            Off-road matrix indicating whether the center vehicle is off-road at any time-step t in the rollout.
            Shape [B, G, T].
        gamma : float
            Discount factor for the rewards. Default is 0.98.
        Returns
        -------
        rewards : torch.Tensor
            The computed rewards for each trajectory in the rollout.
            Shape [B, G]. Each element is the sum of discounted rewards for a trajectory.
        """

        device = delta_dis.device
        B, G, T = delta_dis.shape

        rollout_speed = data_rollout["speed"]                       # [B, G, T]
        rollout_acc = data_rollout["acceleration"]                  # [B, G, T]
        rollout_angular_vel = data_rollout["angular_velocity"]      # [B, G, T]
        rollout_angular_acc = data_rollout["angular_acceleration"]  # [B, G, T]

        # 1) dense reward for every [b, g, t]
        rewards = self.reward_model.get_reward_tensor(
            delta_dis, delta_angle,
            rollout_speed, rollout_acc,
            rollout_angular_vel, rollout_angular_acc,
            collision_matrix.float(), off_road_matrix.float(),
        )  # (B, G, T)

        # 2) apply discount factors γ^t
        gamma_pow = torch.pow(
            torch.as_tensor(gamma, dtype=rewards.dtype, device=device),
            torch.arange(T, dtype=rewards.dtype, device=device)
        ).view(1, 1, T)                 # (1, 1, T)
        rewards = rewards * gamma_pow   # (B, G, T)

        # 3) zero-out steps *after* the first collision, keep the collision step itself
        #   a) cumsum the collision matrix along time axis
        cumsum_coll = torch.cumsum(collision_matrix.int(), dim=2)   # [B, G, T]
        #   b) no collision before the first collision, i.e. cumsum == 0
        alive_before = (cumsum_coll == 0)                  # True until (but excl.) collision
        #   c) keep the collision step itself
        alive_mask   = alive_before | collision_matrix.bool()

        rewards = rewards * alive_mask                     # [B, G, T]

        # 4) return for each trajectory
        return rewards.sum(dim=2)                          # [B, G]


    @torch.inference_mode()
    def get_group_advantage(self,
        batch_center_history_features: List[torch.Tensor],     # [B][Th, C1]
        batch_trajectories: List[torch.Tensor],                # [B][R, M, T, 6]
        batch_probabilities: List[torch.Tensor],               # [B][R, M]
        batch_predictions: List[torch.Tensor],                 # [B][N, T, 5]
        batch_ref_line_pos: List[List[torch.Tensor]],          # [B][R][Tref, 2]
        batch_ref_line_angle: List[List[torch.Tensor]],        # [B][R][Tref]
        batch_others_history_features: List[torch.Tensor],     # [B][Th, N, C2]
        batch_others_cur_actions: List[torch.Tensor],          # [B][N, 3]
        batch_map_features: List[Dict],                        # [B]
        batch_map_objects: List[Dict],                         # [B]
        batch_ref_features: List[Dict],                        # [B]
    ) -> Dict:
        """
        Compute the Group Advantage for the whole rollout buffer.
        Returns a list of dictionaries, each containing the advantage and valid mask for each group.
        """
        batch_data, batch_mask = collate_advantage_info(
            batch_center_history_features,
            batch_trajectories,
            batch_probabilities,
            batch_predictions,
            batch_ref_line_pos,
            batch_ref_line_angle,
            batch_others_history_features,
            batch_others_cur_actions,
            batch_map_features,
            batch_map_objects,
            batch_ref_features,
        )

        # Forward simulation
        batch_rollout = self.forward_simulator.rollout(batch_data, batch_mask)

        # -------------------------- compute GRPO advantage -------------------------- #
        # get delta_angle, delta_dis in local coord
        delta_dis, delta_angle = get_ref_line_info(batch_data, batch_mask, batch_rollout)  # [B, G, T]

        # check collision between center rollout traj and other vehicles rollout traj
        collision_matrix = get_collision_matrix(batch_rollout, batch_mask)  # [B, G, T]

        # check off road
        off_road_matrix = get_off_road_matrix(batch_data, batch_rollout)  # [B, G, T]

        # batch rollout return 
        batch_rollout_return = self.get_rollout_return(
            delta_dis,
            delta_angle,
            batch_rollout,
            collision_matrix,
            off_road_matrix
        )  # [B, G]

        # GRPO Advantage valid mask
        B, G = batch_rollout_return.shape
        batch_adv_mask = batch_mask["traj"][..., 0].reshape(B, G)  # [B, G]

        valid_cnt = batch_adv_mask.sum(dim=1, keepdim=True).clamp(min=1)         # [B, 1]
        valid_returns = batch_rollout_return.masked_fill(~batch_adv_mask, 0.0)   # [B, G]  # mask out invalid return
        # mean
        mean = valid_returns.sum(dim=1, keepdim=True) / valid_cnt                # [B, 1]
        # variance
        diff = (batch_rollout_return - mean).masked_fill(~batch_adv_mask, 0.0)   # [B, G]   # mask out invalid return
        var = diff.pow(2).sum(dim=1, keepdim=True) / valid_cnt
        std = var.sqrt().clamp(min=1e-8)                                         # [B, 1]

        batch_group_advantage = torch.zeros_like(batch_rollout_return) # [B, G]
        batch_group_advantage[batch_adv_mask] = ((batch_rollout_return - mean) / std)[batch_adv_mask]      # [B, G]

        CBVs_group_advantage = [
            batch_group_advantage[b, batch_adv_mask[b]].cpu()   # 1-D tensor of valid G
            for b in range(B)
        ]

        CBVs_group_valid_mask = [
            torch.ones_like(adv, dtype=torch.bool)                # shape == valid G of that b
            for adv in CBVs_group_advantage
        ]

        return {
            "CBVs_group_advantage": CBVs_group_advantage,    # [B][valid_G]
            "CBVs_group_valid_mask": CBVs_group_valid_mask,  # [B][Valid_G]
        } 

