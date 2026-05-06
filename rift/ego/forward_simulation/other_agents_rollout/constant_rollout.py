#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : constant_rollout.py
@Date    : 2025/07/07
'''

from typing import List

import torch

from rift.ego.forward_simulation.track_propagate.batch_kinematic_bicycle_model import BatchKinematicBicycleModel
from rift.ego.forward_simulation.utils.adv_utils import OTHERS_IDX
from rift.ego.forward_simulation.utils.shape_utils import asymmetric_vertices_by_speed


class ConstantPropagateRollout:
    name = "ConstantPropagateRollout"
    """
    This class is responsible for propagating the future states of agents based on
    their initial current states and actions in the virtual domain.
    """
    def __init__(self, rollout_length: int, infer_interval: int, virtual_time_step: float):
        self.rollout_length = rollout_length
        self.T_ratio = infer_interval
        self.virtual_time_step = virtual_time_step
        # for step by step mode
        self.step_index = 0
        self.others_pred_rollout = None
        self.others_pred_vertices = None
        # for propogation paradigm
        self.batch_kinematic_bicycle_model = BatchKinematicBicycleModel(self.virtual_time_step)

    def to(self, device):
        self.batch_kinematic_bicycle_model.to(device)
        return self

    def batch_others_rollout(self, batch_data, batch_mask)-> List[torch.Tensor]:
        """
        Rollout the other agents based on their history states and actions.

        Parameters
        ----------
        batch_data: Padded batch data
            The input data for the tracking simulation.
        batch_mask: Dict[str, torch.Tensor]
            The mask for the batch data, indicating valid items.

        Returns
        -------
        batch other rollout data
        """
        # unpack and shape info
        states = batch_data["others_states"]    # [B, N, C2]
        actions = batch_data["others_act"]      # [B, N, 3]
        others_shape = states[:, :, OTHERS_IDX["width"]:OTHERS_IDX["length"] + 1]      # [B, N, 2]
        # extract tensor shape info
        B, N, _ = states.shape
        _, G, _, _ = batch_data["traj"].shape    # [B, G, T, 2]
        device, dtype = states.device, states.dtype

        cur_loc = states[..., OTHERS_IDX["x"]:OTHERS_IDX["y"] + 1]  # [B, N, 2]
        cur_hdg = states[..., OTHERS_IDX["h"]]                      # [B, N]
        cur_spd = states[..., OTHERS_IDX["speed"]]                  # [B, N]

        # pre-allocate the future rollout for the center vehicle
        batch_others_rollout = torch.empty((B, N, self.rollout_length, 5), device=device, dtype=dtype)  # [B, N, Tr, 5]

        # init t = 0
        batch_others_rollout[..., 0, 0:2] = cur_loc
        batch_others_rollout[..., 0, 2]   = cur_hdg
        batch_others_rollout[..., 0, 3]   = cur_spd * torch.cos(cur_hdg)
        batch_others_rollout[..., 0, 4]   = cur_spd * torch.sin(cur_hdg)

        # flatten [B, N to [B*N]
        loc  = cur_loc.reshape(-1, 2)        # [B*N, 2]
        hdg  = cur_hdg.reshape(-1)           # [B*N]
        spd  = cur_spd.reshape(-1)           # [B*N]
        act  = actions.reshape(-1, 3)        # [B*N, 3]

        # compute the batch_other_rollout
        for t in range(1, self.rollout_length):
            # forecast future states
            loc, hdg, spd = self.batch_kinematic_bicycle_model.forecast_other_vehicles(
                loc, hdg, spd, act
            )
            # back to [B, N] shape
            loc_b  = loc.view(B, N, 2)
            hdg_b  = hdg.view(B, N)
            spd_b  = spd.view(B, N)

            # write into the rollout tensor
            batch_others_rollout[..., t, 0:2] = loc_b
            batch_others_rollout[..., t, 2]   = hdg_b
            batch_others_rollout[..., t, 3]   = spd_b * torch.cos(hdg_b)
            batch_others_rollout[..., t, 4]   = spd_b * torch.sin(hdg_b)

        # compute speed-aware asymmetric vertices (front/back inflation by speed)
        speed_bt = torch.linalg.norm(batch_others_rollout[..., 3:5], dim=-1)  # [B, N, Tr]
        verts_bn = asymmetric_vertices_by_speed(
            center=batch_others_rollout[..., :2],
            heading=batch_others_rollout[..., 2],
            speed=speed_bt,
            base_shape=others_shape,
        )

        others_rollout = batch_others_rollout.unsqueeze(1).expand(-1, G, -1, -1, -1)  # [B, G, N, Tr, 5]
        others_vertices = verts_bn.unsqueeze(1).expand(-1, G, -1, -1, -1, -1)  # [B, G, N, Tr, 4, 2]

        return {
            "others_rollout": others_rollout,     # [B, G, N, Tr, 5]
            "others_vertices": others_vertices    # [B, G, N, Tr, 4, 2]
        }



