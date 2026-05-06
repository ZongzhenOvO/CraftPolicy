#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : closest_step_tracker.py
@Date    : 2025/05/24
'''
import math
from typing import Dict, Tuple
import torch
from rift.cbv.planning.forward_simulation.paradigms.step_tracker import StepTracker
from rift.cbv.planning.forward_simulation.utils.plot_utils import plot_virtual_step_scenario
from rift.cbv.planning.forward_simulation.utils.utils import tree_map, tree_to_device


class ModeStepTracker(StepTracker):
    name = "ModeStepTracker"
    requires_model = True
    """
    This class implements a mode consistent step-by-step tracking simulation paradigm.
    It is used to simulate the behavior of a vehicle that use the PID Controller 
    and the kinematic bicycle model for forward simulation given the specific trajectory.
    """
    def __init__(self, cfg):
        super().__init__(cfg=cfg)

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
        main_dtype, main_device = ref_trajectories.dtype, ref_trajectories.device

        K = BG_valid_index.shape[0]  # number of valid features
        BG = virtual_features_infos["batch_group"]  # B * G
        G = virtual_features_infos["group_num"]  # number of groups (R * M)
        N = virtual_features_infos["others_num"]  # number of others vehicles (N)
        M = self.model.num_modes  # number of modes
        B = BG // G  # batch size

        # prepare the raw R, M index of the ref trajectories
        idx = torch.arange(G, device=self.device, dtype=torch.long)
        ref_modalities = torch.stack((idx // M, idx % M), dim=1).repeat(B, 1)  # [BG, 2]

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
                ref_modalities=ref_modalities[BG_idx_chunk].to(chunk_device),                 # [chunk_size, 2]
            ).to(main_device)  # [chunk_size, T, 6]

            # plot virtual step scenario
            # plot_virtual_step_scenario(chunk_pluto_data, pluto_output, self.infer_interval, step)

        # Calculate total chunks based on chunk size
        total_chunks  = math.ceil(K / self.chunk_size)

        for cid in range(total_chunks):
            _model_infer_chunk(cid)

        return center_rollout_traj, others_rollout_pred  # [BG, T, 6], [BG, N, T_ratio+1, 5]


    def _find_rollout_trajectories(self,
        pluto_output: Dict[str, torch.Tensor],
        ref_modalities: torch.Tensor,   # [BG, 2]
    ):
        """
        Parameters
        ----------
        pluto_output: Dict[str, torch.Tensor]
            The output of the model, containing the virtual probability and other information.
        ref_modalities: torch.Tensor
            The original reference modalities.

        Returns
        -------
        rollout_trajectories : torch.Tensor   # [BG, T, 6]  (local @ curr_ctr)
        """
        virtual_trajectories = pluto_output["trajectory"]  # [BG, R, M, T, 6]

        BG, R, M, T, C = virtual_trajectories.shape
        device = virtual_trajectories.device

        ref_R = ref_modalities[:, 0]  # [BG]
        ref_M = ref_modalities[:, 1]  # [BG]

        batch_idx = torch.arange(BG, device=device, dtype=torch.long)  # [BG]
        rollout_trajectories = virtual_trajectories[batch_idx, ref_R, ref_M]  # [BG, T, 6]

        return rollout_trajectories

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
    # MODEL_DIR = 'rift/cbv/planning/model_ckpt/pluto/pluto_1M_aux_cil.ckpt'

    DATA_DIR = 'rift/cbv/planning/forward_simulation/traj_eval/test/data/'
    PLOT_BATCH_IDX = 0  # Index of the batch to plot

    cfg: DictConfig = OmegaConf.create({
        "rollout_horizon": 40,
        "virtual_time_step": 0.1,
        "infer_interval": 5,
        "chunk_size": 128,
        "others_rollout": "step"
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
    forward_simulator = ModeStepTracker(cfg)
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
