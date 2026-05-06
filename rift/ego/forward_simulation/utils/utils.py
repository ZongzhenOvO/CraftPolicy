#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : utils.py
@Date    : 2025/06/24
'''

import torch
from typing import List, Dict, Tuple
from torch.nn.utils.rnn import pad_sequence

from typing import Any, Callable, Dict

from rift.ego.forward_simulation.utils.traj_utils import traj_extend


def tree_map(fn: Callable[[torch.Tensor], torch.Tensor], tree: Dict[str, Any]) -> Dict[str, Any]:
    return {k: tree_map(fn, v) if isinstance(v, dict) else fn(v) for k, v in tree.items()}

def tree_to_device(tree: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return tree_map(lambda x: x.to(device, non_blocking=True), tree)

def move_dict_to_device(tree: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return tree_map(
        lambda x: x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x,
        tree
    )


def pad_dict(batch_dict: List[Dict[str, torch.Tensor]]):
    padded_data_dict = {
        k: pad_sequence(
            [f[k] for f in batch_dict], batch_first=True
        )
        for k in batch_dict[0].keys()
    }
    return padded_data_dict


def pad_single_list(
    tensor_list: List[torch.Tensor],
    pad_value: float = 0.0,
    pad_type: str = 'constant'  # padding type can be 'constant' or 'previous'
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generic N-D padding helper.
    Given a list of tensors whose *leading* dimensions may differ,
    produce a dense tensor of shape [B, …max(dims)…, *rest*]
    and a Boolean mask that marks valid items.
    
    Parameters
    ----------
    pad_type: str
        If 'constant', padding is done with pad_value (default 0.0).
        If 'previous', padding is done with the previous valid value.
    """
    B = len(tensor_list)
    # Shape of each tensor, e.g. (R, M, T, 6)
    shapes = [t.shape for t in tensor_list]
    max_shape = [max(s[d] for s in shapes) for d in range(len(shapes[0]))]

    dtype, device = tensor_list[0].dtype, tensor_list[0].device
    padded = tensor_list[0].new_full((B, *max_shape), pad_value)  # dense tensor
    mask = torch.zeros((B, *max_shape[:-len(tensor_list[0].shape[-1:])]),
                       dtype=torch.bool, device=device)  # only ragged axes

    for b, t in enumerate(tensor_list):
        slices = (b, *[slice(0, s) for s in t.shape])
        mask_slices = (b, *[slice(0, s) for s in t.shape[:-len(t.shape[-1:])]])

        padded[slices] = t
        mask[mask_slices] = True

        # Padding the -2 dimension with the previous valid value (for certain inputs)
        if pad_type == 'previous' and t.shape[-2] < max_shape[-2]:
            for i in range(t.shape[-2], max_shape[-2]):
                padded[b, i] = padded[b, t.shape[-2] - 1]  # Copy the previous value
                mask[b, i] = False  # Mark these padded positions as invalid

    return padded, mask


def collate_advantage_info(
    batch_ego_status: List[Dict],                # [B]
    batch_trajectories: List[torch.Tensor],      # [B][G, T, 2]
    batch_logits: List[torch.Tensor],            # [B][G]
    batch_global_route: List[torch.Tensor],      # [B][r_len, 3]
    batch_ego_state: List[torch.Tensor],         # [B][8]
    batch_others_states: List[torch.Tensor],     # [B][N, 8]
    batch_others_actions: List[torch.Tensor],    # [B][N, 3]
    batch_map_polygons: List[Dict],              # [B]Dict
    pad_value: float = 0.0
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Convert the ragged batch into padded tensors plus masks.
    """
    padded, mask = {}, {}

    # candidate trajectories [G, T, 2] and probabilities [G]
    padded["traj"], mask["traj"] = pad_single_list(
        batch_trajectories, pad_value
    )  # -> [B, G, T, 2], [B, G, T]
    padded["traj"] = traj_extend(padded["traj"])  # extend to 3s horizon

    padded["logits"], mask["logits"] = pad_single_list(
        batch_logits, pad_value
    )  # -> [B, G], [B, G]

    # global route           [r_len, 3]
    padded["global_route"], mask["global_route"] = pad_single_list(
        batch_global_route, pad_value, 'previous'
    )  # -> [B, r_len, 3], [B, r_len]

    # ego state                 [8]
    padded["ego_state"], mask["ego_state"] = pad_single_list(
        batch_ego_state, pad_value
    )  # -> [B, 8], [B,]

    # other-agents states      [N, 8]
    padded["others_states"], mask["others_states"] = pad_single_list(
        batch_others_states, pad_value
    )  # -> [B, N_max, 8], [B, N_max]

    # other-agents actions     [N, 3]
    padded["others_act"], mask["others_act"] = pad_single_list(
        batch_others_actions, pad_value
    )  # -> [B, N_max, 3], [B, N_max]

    padded["ego_status"] = batch_ego_status
    mask["ego_status"] = None  # not applicable

    padded["map_polys"] = batch_map_polygons
    mask["map_polys"] = None  # not applicable

    return padded, mask