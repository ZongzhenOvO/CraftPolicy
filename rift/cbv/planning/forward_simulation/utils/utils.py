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


def tree_map(fn: Callable[[torch.Tensor], torch.Tensor], tree: Dict[str, Any]) -> Dict[str, Any]:
    return {k: tree_map(fn, v) if isinstance(v, dict) else fn(v) for k, v in tree.items()}

def tree_to_device(tree: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return tree_map(lambda x: x.to(device, non_blocking=True), tree)

def tree_to_torch_device(tree: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return tree_map(lambda x: torch.from_numpy(x).to(device, non_blocking=True), tree)


def pad_double_list(
    double_list_tensor: List[List[torch.Tensor]],   # [B][R][Tref, N]
    pad_value: float = 0.0,                         # Padding value, used when 'constant' padding
    pad_type: str = 'previous'                      # Padding type, 'previous' for using previous valid value in Tref dimension
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pads the batch of reference line positions.
    
    Parameters:
    -----------
    double_list_tensor : List[List[torch.Tensor]]
        A list of batches containing reference line tensors. Each tensor is of shape [R][Tref, N],
        where R is the number of reference lines and Tref is the time dimension length.
        
    pad_value : float, optional
        The padding value to use when pad_type is 'constant'. Default is 0.0.
    
    pad_type : str, optional
        Padding type, either 'constant' or 'previous'. 'previous' uses the last valid value in the Tref dimension
        to pad, 'constant' fills with pad_value. Default is 'previous'.
    
    Returns:
    --------
    padded_batch : torch.Tensor
        A tensor of shape [B, R_max, Tref_max, N], where B is the batch size, 
        R_max is the maximum number of reference lines across the batch, 
        and Tref_max is the maximum time steps.
        
    mask_batch : torch.Tensor
        A boolean tensor of shape [B, R_max, Tref_max], where True indicates valid data and False indicates padding.
    """
    B = len(double_list_tensor)  # Get the batch size
    # Get the maximum R and Tref across the entire batch
    max_R = max(len(r) for r in double_list_tensor)
    max_Tref = max(t.shape[0] for r in double_list_tensor for t in r)

    # Determine N from the first tensor in the batch (since N is fixed for each list)
    N = double_list_tensor[0][0].shape[1]
    
    # Initialize the padded tensor and mask tensor
    dtype, device = double_list_tensor[0][0].dtype, double_list_tensor[0][0].device
    padded_batch = torch.full((B, max_R, max_Tref, N), pad_value, dtype=dtype, device=device)
    mask_batch = torch.zeros((B, max_R, max_Tref), dtype=torch.bool, device=device)
    lengths = torch.zeros((B, max_R), dtype=torch.long, device=device)
    
    # Process each batch
    for b_idx, batch in enumerate(double_list_tensor):
        # First, process each reference line in the batch (padding the Tref dimension with 'previous' padding)
        for r_idx, ref_line in enumerate(batch):
            max_tref = ref_line.shape[0]
            # Pad the Tref dimension with 'previous' padding (fill missing time steps with the last valid value)
            padded_batch[b_idx, r_idx, :max_tref] = ref_line

            # If pad_type is 'previous', fill the remaining time steps with the last valid value
            if pad_type == "previous" and max_tref < max_Tref:
                padded_batch[b_idx, r_idx, max_tref:] = ref_line[-1]

            lengths[b_idx, r_idx] = max_tref
        
    t_idx = torch.arange(max_Tref, device=device).view(1, 1, -1)  # [1,1,T]
    mask_batch = t_idx < lengths.unsqueeze(-1)
    
    return padded_batch, mask_batch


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

        # Padding the Tref dimension with the previous valid value (for certain inputs)
        if pad_type == 'previous' and t.shape[-2] < max_shape[-2]:
            # Only apply this if the tensor has the Tref dimension
            for i in range(t.shape[-2], max_shape[-2]):
                padded[b, i] = padded[b, t.shape[-2] - 1]  # Copy the previous value
                mask[b, i] = False  # Mark these padded positions as invalid

    return padded, mask

def pad_dict(batch_dict: List[Dict[str, torch.Tensor]]):
    padded_data_dict = {
        k: pad_sequence(
            [f[k] for f in batch_dict], batch_first=True
        )
        for k in batch_dict[0].keys()
    }
    return padded_data_dict


def collate_advantage_info(
    batch_center_history_features: List[torch.Tensor],   # [B][Th, C1]
    batch_trajectories: List[torch.Tensor],              # [B][R, M, T, 6]
    batch_probabilities: List[torch.Tensor],             # [B][R, M]
    batch_predictions: List[torch.Tensor],               # [B][N, T, 5]
    batch_ref_line_pos: List[List[torch.Tensor]],        # [B][R][Tref, 2]
    batch_ref_line_angle: List[List[torch.Tensor]],      # [B][R][Tref]
    batch_others_history_features: List[torch.Tensor],   # [B][Th, N, C2]
    batch_others_cur_actions: List[torch.Tensor],        # [B][N, 3]
    batch_map_features: List[Dict],                      # [B]Dict
    batch_map_polygons: List[Dict],                      # kept as-is
    batch_ref_features: List[Dict],                      # [B]Dict
    pad_value: float = 0.0
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Convert the ragged batch into padded tensors plus masks.
    """
    padded, mask = {}, {}

    # 1) center history features  [Th, C1]
    padded["center_hist_feats"], mask["center_hist_feats"] = pad_single_list(
        batch_center_history_features, pad_value
    )  # -> [B, Th_max, C1], [B, Th_max]

    # 2) candidate trajectories [R, M, T, 6] and probabilities [R, M]
    padded["traj"], mask["traj"] = pad_single_list(
        batch_trajectories, pad_value
    )  # -> [B, R_max, M, T, 6], [B, R_max, M, T]
    padded["prob"], mask["prob"] = pad_single_list(
        batch_probabilities, pad_value
    )  # -> [B, R_max, M], [B, R_max, M]

    # 3) reference line (pos)     [R, Tref, 2] - pad previous values for Tref dimension
    # Flatten the nested list but keep B and R structure
    padded["ref_pos"], mask["ref_pos"] = pad_double_list(
        batch_ref_line_pos,
        pad_value,
        pad_type='previous'
    )  # -> [B, R_max, Tref, 2], [B, R_max, Tref]

    # 4) reference line (angle)   [R, Tref, 1] - pad previous values for Tref dimension
    batch_ref_line_angle = [[t.unsqueeze(-1) for t in r] for r in batch_ref_line_angle]
    padded_ref_ang, mask_ref_ang = pad_double_list(
        batch_ref_line_angle,
        pad_value,
        pad_type='previous'
    )  # -> [B, R_max, Tref, 1], [B, R_max, Tref]
    padded["ref_ang"], mask["ref_ang"] = padded_ref_ang.squeeze(-1), mask_ref_ang  # remove the last dimension

    # 5) other-agents histories   [Th, N, C2]
    padded["others_hist_feats"], mask["others_hist_feats"] = pad_single_list(
        batch_others_history_features, pad_value
    )  # -> [B, Th_max, N_max, C2], [B, Th_max, N_max]

    # 6) other-agents predictions [N, T, 5]
    padded["others_pred"], mask["others_pred"] = pad_single_list(
        batch_predictions, pad_value
    )  # -> [B, N_max, T, 5], [B, N_max, T]

    # 7) other-agents actions     [N, 3]
    padded["others_act"], mask["others_act"] = pad_single_list(
        batch_others_cur_actions, pad_value
    )  # -> [B, N_max, 3], [B, N_max]

    # 8) map features and map objects stay ragged
    padded["map_feats"] = pad_dict(
        batch_map_features
    )  # -> Dict of padded tensors

    # 9) reference lines stay ragged
    padded["ref_feats"] = pad_dict(
        batch_ref_features
    )  # -> Dict of padded tensors

    padded["map_polys"] = batch_map_polygons
    mask["map_polys"] = None  # not applicable

    return padded, mask