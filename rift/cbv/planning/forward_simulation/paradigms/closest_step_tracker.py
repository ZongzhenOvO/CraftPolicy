#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : closest_step_tracker.py
@Date    : 2025/05/24
'''
import math
from typing import Dict, List, Optional, Tuple
import torch
from rift.cbv.planning.forward_simulation.paradigms.step_tracker import StepTracker
from rift.cbv.planning.forward_simulation.utils.plot_utils import plot_virtual_step_scenario
from rift.cbv.planning.forward_simulation.utils.utils import tree_map, tree_to_device


class ClosestStepTracker(StepTracker):
    name = "ClosestStepTracker"
    requires_model = True
    """
    This class implements a closest step-by-step tracking simulation paradigm.
    It is used to simulate the behavior of a vehicle that use the PID Controller 
    and the kinematic bicycle model for forward simulation given the specific trajectory.
    """
    def __init__(self, cfg):
        super().__init__(cfg=cfg)
        self.prob_mask_threshold = 0.01  # Threshold for virtual probability masking

    def model_forward(self,
        virtual_features_infos,      # Dict
        ref_trajectories,            # [BG, T, 6]
        rollout_center,              # List[(BG, 2)]
        rollout_heading,             # List[(BG, 1)]
        step,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward the model with the virtual feature.

        Parameters
        ----------
        virtual_features_infos: Dict
            The virtual features to be used for building virtual features
        ref_trajectories: torch.Tensor
            The original candidate trajectories, shape [BG, T, 6].
        rollout_center: List[torch.Tensor]
            The rollout center positions at each step, used for inference.
        rollout_heading: List[torch.Tensor]
            The rollout heading angles at each step, used for inference.
        step: int
            The current step of the rollout, used for logging and debugging.

        Returns
        -------
        torch.Tensor
            The center rollout trajectory [BG, T, 6]
            The others rollout prediction [BG, N, T_ratio+1, 5]
        """
        BG_valid_index = virtual_features_infos["BG_valid_index"]  # [K]
        K = BG_valid_index.shape[0]  # number of valid features
        BG = virtual_features_infos["batch_group"]  # B * G
        G = virtual_features_infos["group_num"]  # number of groups (R * M)
        N = virtual_features_infos["others_num"]  # number of others vehicles (N)
        main_dtype, main_device = ref_trajectories.dtype, ref_trajectories.device

        # prepare the center rollout trajectory [BG, T, 6]
        center_rollout_traj = torch.empty_like(ref_trajectories)
        # prepare the others rollout prediction [BG, N, T_ratio+1, 5]
        others_rollout_pred = torch.empty(BG, N, self.infer_interval, 5, dtype=main_dtype, device=main_device)

        @torch.inference_mode()
        def _model_infer_chunk(chunk_id: int) -> Tuple[int, torch.Tensor, torch.Tensor]:
            chunk_device = self.device

            start, end = chunk_id * self.chunk_size, min((chunk_id + 1) * self.chunk_size, K)
            BG_idx_chunk = BG_valid_index[start:end]  # [chunk_size] indices of the current chunk
            B_idx_chunk = BG_idx_chunk // G           # [chunk_size] batch indices
            # extract specific B data
            BG_center_features = virtual_features_infos["BG_center_features"][BG_idx_chunk].to(chunk_device)  # [chunk_size, Th, C1]
            BG_others_features = virtual_features_infos["BG_others_features"][BG_idx_chunk].to(chunk_device)  # [chunk_size, N, Th, C2]
            # extract the map and ref features for the current chunk
            map_features = tree_map(
                lambda x: x[B_idx_chunk], virtual_features_infos["map_features"]
            )  # Dict of padded tensor, [chunk_size]
            map_features = tree_to_device(map_features, chunk_device)  # move to the current chunk device
            ref_features = tree_map(
                lambda x: x[B_idx_chunk], virtual_features_infos["ref_features"]
            )  # Dict of padded tensor, [chunk_size]
            ref_features = tree_to_device(ref_features, chunk_device)  # move to the current chunk device
            # Pluto Data
            chunk_pluto_data = self.virtual_feature_builder.build_feature(
                BG_center_features=BG_center_features,      # [chunk_size, Th, C1]
                BG_other_features=BG_others_features,       # [chunk_size, N, Th, C2]
                map_features=map_features,                  # [chunk_size] chunked map features
                ref_features=ref_features,                  # [chunk_size] chunked ref features
            )
            # forward inference
            pluto_output = self.model(chunk_pluto_data)

            # fill the others rollout prediction [chunk_size, N, T_ratio, 5]
            others_rollout_pred[BG_idx_chunk] = pluto_output["output_prediction"][:, :, :self.infer_interval, :].to(main_device)
            # fill the center rollout trajectory [chunk_size, T, 6]
            center_rollout_traj[BG_idx_chunk] = self._find_rollout_trajectories(
                pluto_output=pluto_output,
                pluto_data=chunk_pluto_data,
                ref_trajectories=ref_trajectories[BG_idx_chunk].to(chunk_device),             # [chunk_size, T, 6]
                rollout_center=[c[BG_idx_chunk].to(chunk_device) for c in rollout_center],    # List[(chunk_size, 2)]
                rollout_heading=[h[BG_idx_chunk].to(chunk_device) for h in rollout_heading],  # List[(chunk_size, 1)]
            ).to(main_device)  # [chunk_size, T, 6]

            # plot virtual step scenario
            # plot_virtual_step_scenario(chunk_pluto_data, pluto_output, self.infer_interval, step)

        # Calculate total chunks based on chunk size
        total_chunks  = math.ceil(K / self.chunk_size)

        for cid in range(total_chunks):
            _model_infer_chunk(cid)

        return center_rollout_traj, others_rollout_pred  # [BG, T, 6], [BG, N, T_ratio+1, 5]

    def _find_rollout_trajectories(
        self,
        pluto_output: Dict[str, torch.Tensor],
        pluto_data: Dict[str, torch.Tensor],
        ref_trajectories: torch.Tensor,      # [BG, T, 6]  (local @ orig_ctr, orig_hd)
        rollout_center: List[torch.Tensor],  # List[[BG, 2]]
        rollout_heading: List[torch.Tensor], # List[[BG, 1]]
    ) -> torch.Tensor:
        """
        Select, per sample, the candidate trajectory (among R*M) that is closest to the
        reference trajectory *after the current step*, measured by ADE with proper time alignment.

        Key fixes vs. the previous version:
        1) Proper time alignment: candidate step t=0 is compared to ref step t=idx_g,
            so we compare cand[:, :, 0 : (T-idx_g)] with gt[:, idx_g : T], not just
            masking earlier ref steps.
        2) Robust fallback: if all candidates are filtered out by probability threshold,
            we fall back to the true argmin ADE computed without the probability mask.

        Returns
        -------
        rollout_trajectories : torch.Tensor   # [BG, T, 6] (local @ current center/heading)
        """

        # ------------------- Read model outputs -------------------
        # virtual_trajectories: [BG, R, M, T, 6] in the *current* local frame
        # virtual_probability:  [BG, R, M]
        virtual_trajectories = pluto_output["trajectory"]
        virtual_probability  = pluto_output["probability"]

        # Mask probabilities of invalid reference lines so they won't be selected
        # ref_padding_mask: [BG, R] -> True if that ref-line is invalid
        ref_padding_mask = ~pluto_data["reference_line"]["valid_mask"].any(-1)  # [BG, R]
        virtual_probability = virtual_probability.masked_fill(
            ref_padding_mask.unsqueeze(-1), -1e8
        )  # [BG, R, M]

        # ------------------- Shapes & device -------------------
        BG, R, M, T, _ = virtual_trajectories.shape
        device = ref_trajectories.device

        # ------------------- Flatten candidates to K=R*M -------------------
        # cand_traj: [BG, K, T, 6], cand_prob: [BG, K]
        cand_traj = virtual_trajectories.view(BG, -1, T, 6)
        cand_prob = virtual_probability.view(BG, -1)
        K = cand_traj.shape[1]

        # Probability-based validity mask; candidates below threshold will be excluded
        valid_mask = cand_prob > self.prob_mask_threshold  # [BG, K]

        # ------------------- Transform GT only: orig-frame -> world -> current-frame -------------------
        # ref_trajectories are local to the *original* frame at rollout step 0.
        # We convert them to the *current* frame (center/heading = last step) so that
        # both GT and candidates share the same coordinates.
        orig_ctr, orig_hd = rollout_center[0], rollout_heading[0]   # [BG,2], [BG,1]
        curr_ctr, curr_hd = rollout_center[-1], rollout_heading[-1] # [BG,2], [BG,1]

        gt_world = self.local2world(ref_trajectories, orig_ctr, orig_hd)  # [BG, T, 6]
        gt_curr  = self.world2local(gt_world, curr_ctr, curr_hd)          # [BG, T, 6]

        # ------------------- Find the current-alignment index idx_g per sample -------------------
        # We align candidate step t=0 to the GT step that is closest to the current center (0,0).
        # That step index is:
        #     idx_g = argmin_t || gt_curr[t, :2] - (0,0) ||^2
        xy = gt_curr[..., :2]                                  # [BG, T, 2]
        dist_sq = (xy ** 2).sum(-1)                            # [BG, T]
        idx_g = dist_sq.argmin(dim=-1)                         # [BG]  integer offsets per sample

        # ------------------- Build time-aligned GT slice (vectorized) -------------------
        # We want to compare:
        #   cand[:, :, 0:L]  vs  gt[:, idx_g : idx_g + L]
        # where L = T - idx_g (per-sample). We do this by gathering a shifted GT view
        # and masking steps beyond L for each sample.
        arange_T = torch.arange(T, device=device)              # [T]
        # gather_idx[b, t] = min(idx_g[b] + t, T-1) for safe indexing
        gather_idx = (idx_g[:, None] + arange_T[None, :]).clamp(max=T - 1)  # [BG, T]
        # valid time mask per sample: True for t < (T - idx_g[b])
        valid_len = (T - idx_g).clamp(min=1)                   # [BG]
        time_mask = (arange_T[None, :] < valid_len[:, None])   # [BG, T], bool

        # Gather shifted GT in current frame: [BG, T, 2]
        gt_xy_shifted = gt_curr[..., :2].gather(
            dim=1, index=gather_idx[..., None].expand(BG, T, 2)
        )  # [BG, T, 2]

        # ------------------- ADE computation with alignment -------------------
        # Expand GT for broadcasting against K candidates:
        #   cand_xy:       [BG, K, T, 2]
        #   gt_xy_shifted: [BG, 1, T, 2]
        cand_xy = cand_traj[..., :2]                            # [BG, K, T, 2]
        gt_xy_b = gt_xy_shifted[:, None, :, :]                  # [BG, 1, T, 2]

        # Per-step squared distance:
        diff_sq = ((cand_xy - gt_xy_b) ** 2).sum(-1)            # [BG, K, T]

        # Apply per-sample valid time mask (broadcast on K):
        time_mask_f = time_mask[:, None, :].to(diff_sq.dtype)   # [BG, 1, T] -> [BG, K, T]
        diff_sq_masked = diff_sq * time_mask_f                  # [BG, K, T]

        # Average only over valid steps: L_b = (T - idx_g[b])
        L = valid_len.to(diff_sq.dtype)[:, None]                # [BG, 1]
        ade_sq_base = diff_sq_masked.sum(-1) / L                # [BG, K]

        # ------------------- Apply probability mask + safe fallback -------------------
        # Primary: exclude candidates with prob <= threshold
        ade_sq = ade_sq_base.clone()
        ade_sq = ade_sq.masked_fill(~valid_mask, float("inf"))  # [BG, K]

        # Choose best among valid ones
        best_k_primary = ade_sq.argmin(dim=-1)                  # [BG]

        # Fallback when no candidate passes the prob threshold (row all inf)
        has_any_valid = valid_mask.any(dim=-1)                  # [BG]
        best_k_fallback = ade_sq_base.argmin(dim=-1)            # [BG] (no prob filtering)

        best_k = torch.where(has_any_valid, best_k_primary, best_k_fallback)  # [BG]

        # ------------------- Gather the best candidate per sample -------------------
        batch_idx = torch.arange(BG, device=device)
        best_traj = cand_traj[batch_idx, best_k]                # [BG, T, 6]

        return best_traj  # [BG, T, 6] (local @ current center/heading)


    def local2world(
        self,
        local_xyz: torch.Tensor,    # [BG, *S, 6]
        center:     torch.Tensor,   # [BG, 2]
        heading:    torch.Tensor    # [BG, 1]
    ) -> torch.Tensor:
        """
        x_w =  cos*h * x_l - sin*h * y_l + c_x
        y_w =  sin*h * x_l + cos*h * y_l + c_y
        """
        xy_local, rest = local_xyz[..., :2], local_xyz[..., 2:]            # [BG, *S, 2], [BG, *S, C]

        cos_h = torch.cos(heading.squeeze(-1))                             # [BG, ]
        sin_h = torch.sin(heading.squeeze(-1))                             # [BG, ]

        # broadcast helpers: [BG, 1, 1, …]  same rank as xy_local without last dim
        expand = [slice(None)] + [None]*(xy_local.ndim - 2)                # eg [BG, 1, 1]
        cos_h = cos_h[expand]
        sin_h = sin_h[expand]
        c_x, c_y = center[:, 0][expand], center[:, 1][expand]

        x_l, y_l = xy_local[..., 0], xy_local[..., 1]
        x_w =  cos_h * x_l - sin_h * y_l + c_x
        y_w =  sin_h * x_l + cos_h * y_l + c_y
        xy_world = torch.stack((x_w, y_w), dim=-1)

        return torch.cat((xy_world, rest), dim=-1)                         # [BG, *S, 6]

    def world2local(self,
        world_xyz: torch.Tensor,   # [BG, *S, 6]
        center:    torch.Tensor,   # [BG, 2]   (same frame that world_xyz is expressed in)
        heading:   torch.Tensor    # [BG, 1]
    ) -> torch.Tensor:
        """
        Inverse of `local2world`.

        Given world–frame coordinates (x_w, y_w) and the reference pose
        (center, heading), convert them back to the local frame of that pose.

            [x_w]   = R(h) · [x_l] + c
            [y_w]           [y_l]

        where   R(h) = [[cos, -sin],
                        [sin,  cos]]

        Because R(h) is orthogonal, the inverse is its transpose:

            [x_l] = R(h)^T · ([x_w] – c)
            [y_l]               [y_w]

        i.e.
            x_l =  cos*h * (x_w − c_x) + sin*h * (y_w − c_y)
            y_l = −sin*h * (x_w − c_x) + cos*h * (y_w − c_y)
        """
        # ---------- split xyz ----------
        xy_world, rest = world_xyz[..., :2], world_xyz[..., 2:]       # [BG,*S,2], [BG,*S,C]

        # ---------- pre-compute trigonometry ----------
        cos_h = torch.cos(heading.squeeze(-1))                        # [BG]
        sin_h = torch.sin(heading.squeeze(-1))                        # [BG]

        # ---------- broadcast to data rank ----------
        expand = [slice(None)] + [None] * (xy_world.ndim - 2)         # e.g., [BG,1,1]
        cos_h = cos_h[expand]                                         # [BG,1,1,…]
        sin_h = sin_h[expand]
        c_x, c_y = center[:, 0][expand], center[:, 1][expand]         # [BG,1,1,…]

        # ---------- translate then rotate (Rᵀ) ----------
        x_w, y_w = xy_world[..., 0] - c_x, xy_world[..., 1] - c_y     # shift origin
        x_l =  cos_h * x_w + sin_h * y_w                              # rotate back
        y_l = -sin_h * x_w + cos_h * y_w
        xy_local = torch.stack((x_l, y_l), dim=-1)                    # [BG,*S,2]

        return torch.cat((xy_local, rest), dim=-1)                    # [BG,*S,6]


if __name__ == "__main__":
    import torch
    import glob
    import os
    import time
    import pickle
    from rift.cbv.planning.pluto.model.pluto_model import PlanningModel
    from rift.cbv.planning.forward_simulation.utils.plot_utils import ForwardSimPlotter
    from rift.cbv.planning.forward_simulation.utils.utils import collate_advantage_info
    from omegaconf import OmegaConf, DictConfig

    # Set device
    if not torch.cuda.is_available():
        os.environ["MODEL_DEVICE"] = 'cpu'
        DEVICE = 'cpu'
    else:
        os.environ["MODEL_DEVICE"] = 'cuda'
        DEVICE = 'cuda'

    MODEL_DIR = 'rift/cbv/planning/model_ckpt/rift_pluto/rift_plus.ckpt'
    DATA_DIR = 'rift/cbv/planning/forward_simulation/traj_eval/test/data/'
    PLOT_BATCH_IDX = 0  # Index of the batch to plot

    cfg: DictConfig = OmegaConf.create({
        "rollout_horizon": 40,
        "virtual_time_step": 0.1,
        "infer_interval": 5,
        "chunk_size": 128,
        "others_rollout": "pred"
    })

    batch_center_history_features = []
    batch_trajectories = []
    batch_probabilities = []
    batch_predictions = []
    batch_ref_line_pos = []
    batch_ref_line_angle = []
    batch_others_history_features = []
    batch_others_cur_actions = []
    batch_map_features = []
    batch_map_polygons = []
    batch_ref_features = []

    # Path to the data file
    filename_list = glob.glob(os.path.join(DATA_DIR, 'simdata_Town03*.pkl'))

    load_time_start = time.time()
    for file_path in filename_list:
        # Load the data
        with open(file_path, 'rb') as f:
            sim_data = pickle.load(f)

        batch_center_history_features.append(sim_data['center_history_features'])  # List[torch.Tensor]
        batch_trajectories.append(sim_data['trajectories'])  # List[torch.Tensor]
        batch_probabilities.append(sim_data['probabilities'])  # List[torch.Tensor]
        batch_predictions.append(sim_data['predictions'])  # List[torch.Tensor]
        batch_ref_line_pos.append(sim_data['ref_line_pos'])  # List[List[torch.Tensor]]
        batch_ref_line_angle.append(sim_data['ref_line_angle'])  # List[List[torch.Tensor]]
        batch_others_history_features.append(sim_data['others_history_features'])  # List[List[torch.Tensor]]
        batch_others_cur_actions.append(sim_data['others_cur_actions'])  # List[torch.Tensor]
        batch_map_features.append(sim_data['map_features'])  # List[Dict]
        batch_map_polygons.append(sim_data['map_polygons'])  # List[Dict]
        batch_ref_features.append(sim_data['ref_features'])  # List[Dict]
    load_time_end = time.time()
    print(f"[INFO] Load batches of data, time:{load_time_end - load_time_start:.2f} seconds")
    
    collate_time_start = time.time()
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
        batch_map_polygons,
        batch_ref_features,
    )
    collate_time_end = time.time()
    print(f"[INFO] Collate batches of data, time:{collate_time_end - collate_time_start:.2f} seconds")

    # Load the model
    pluto_model = PlanningModel(radius=120)
    ckpt = torch.load(MODEL_DIR, map_location=DEVICE)
    state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items()}
    pluto_model.load_state_dict(state_dict, strict=True)  # Load the model state dict
    pluto_model = pluto_model.to(DEVICE)  # Move the model to the correct device

    # Instantiate the forward_simulator
    forward_simulator = ClosestStepTracker(cfg)
    forward_simulator.set_model(pluto_model)  # Set the model for the tracker

    forward_time_start = time.time()
    batch_rollout = forward_simulator.rollout(batch_data, batch_mask)
    forward_time_end = time.time()
    print(f"[INFO] Forward simulation finished, time:{forward_time_end - forward_time_start:.2f} seconds")

    SimPlotter = ForwardSimPlotter()
    SimPlotter.plot_forward_simulation_results(
        batch_data=batch_data,
        batch_rollout=batch_rollout,
        batch_mask=batch_mask,
        tracker_name=forward_simulator.name,
        plot_batch_idx=PLOT_BATCH_IDX
    )
