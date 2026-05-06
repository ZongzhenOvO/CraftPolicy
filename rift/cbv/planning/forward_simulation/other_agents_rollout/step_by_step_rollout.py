#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : step_by_step_rollout.py
@Date    : 2025/07/07
'''

from typing import List
import torch

from rift.cbv.planning.forward_simulation.feature_builder.history_feature_builder import CIDX
from rift.cbv.planning.forward_simulation.other_agents_rollout.utils import convert_to_global_coordinates


class StepByStepPredictRollout:
    name = "StepByStepPredictRollout"
    """
    This class is responsible for predicting the future states of agents based on
    their current states and actions in the virtual domain through step by step prediction.
    """

    def __init__(self, rollout_length: int, infer_interval: int, virtual_time_step: float):
        self.rollout_length = rollout_length
        self.T_ratio = infer_interval
        self.virtual_time_step = virtual_time_step

    def init_rollout(self, batch_data, batch_mask, group_num):
        """
        Initialize the rollout for the other agents based on their history states and actions.

        Parameters
        ----------
        batch_data: Padded batch data
            The input data for the tracking simulation.
        batch_mask: Dict[str, torch.Tensor]
            The mask for the batch data, indicating valid items.
        group_num: int
            The number of groups in the batch data.

        Returns
        -------
        None
        """
        others_pred = batch_data["others_pred"]  # [B, N, T, 5]
        center_history_features = batch_data["center_hist_feats"]  # [B, Th, C1]
        cur_rear_pos = center_history_features[:, -1, CIDX["rear_x"]:CIDX["rear_y"]+1]    # [B, 2]
        cur_rear_heading = center_history_features[:, -1, CIDX["rear_h"]]                   # [B]
        
        # for coordinate transformation
        origin = cur_rear_pos.repeat_interleave(group_num, dim=0).unsqueeze(1).unsqueeze(2) # [BG, 1, 1, 2]
        angle = cur_rear_heading.repeat_interleave(group_num, dim=0).unsqueeze(1).unsqueeze(2).unsqueeze(3)  # [BG, 1, 1, 1]
        B, N, _, _ = others_pred.shape
        BG = B * group_num

        # take the prediction from 1 to T_ratio
        others_pred = (others_pred[:, :, :self.T_ratio, :]  # [B, N, T_ratio, 5]
               .unsqueeze(1)                                # [B, 1, N, T_ratio, 5]
               .expand(-1, group_num, -1, -1, -1)           # [B, G, N, T_ratio, 5]
               .reshape(BG, N, self.T_ratio, 5))            # [BG, N, T_ratio, 5]

        next_others_states = convert_to_global_coordinates(
            others_rollout_pred=others_pred,
            origin=origin,
            angle=angle,
        )  # [BG, N, T_ratio, 5]

        return next_others_states
    
    def update_step_rollout(self,
        others_rollout: List[torch.Tensor],  # List[[BG, N, 5]]
        others_rollout_pred: torch.Tensor,  # [BG, N, T_ratio, 5]
        center_global_pos: torch.Tensor,  # [BG, 2]
        center_global_heading: torch.Tensor,  # [BG, 1]
    ):
        """
        Update the rollout for the other agents based on the predicted trajectories.

        Parameters
        ----------
        others_rollout: List[torch.Tensor]
            The current rollout states of the other agents.
        others_rollout_pred: torch.Tensor
            The predicted trajectories of the other agents.

        Returns
        -------
        List[torch.Tensor]
            The updated rollout states of the other agents.
        """
        origin = center_global_pos.unsqueeze(1).unsqueeze(2)  # [BG, 1, 1, 2]
        angle = center_global_heading.unsqueeze(2).unsqueeze(3)  # [BG, 1, 1, 1]

        # Update the others rollout with the predicted trajectories
        global_others_rollout_pred = convert_to_global_coordinates(
            others_rollout_pred=others_rollout_pred,
            origin=origin,
            angle=angle,
        )  # [BG, N, T_ratio, 5]
        others_rollout.extend(torch.unbind(global_others_rollout_pred, dim=2))

        return others_rollout





