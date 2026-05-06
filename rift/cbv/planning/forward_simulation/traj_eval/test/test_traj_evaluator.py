#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : test_traj_evaluator.py
@Date    : 2025/06/05
'''
import torch
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict, List
from shapely import MultiPolygon, Polygon

from nuplan_plugin.maps.maps_datatypes import SemanticMapLayer
from rift.cbv.planning.forward_simulation.traj_eval.collision_check import get_collision_matrix
from rift.cbv.planning.forward_simulation.traj_eval.off_road_check import get_off_road_matrix
from rift.cbv.planning.forward_simulation.traj_eval.ref_line_check import get_ref_line_info
from rift.cbv.planning.pluto.model.pluto_model import PlanningModel
from rift.cbv.planning.forward_simulation.traj_eval.traj_evaluator import TrajEvaluator

COLORS = {
    'dark_blue': '#2878B5',
    'light_blue': '#9AC9DB',
    'dark_red': '#C82423',
    'light_red': '#F8AC8C',
    'sky_blue': '#82B0D2',
    'purple': '#A45DB5',
    'light_purple': '#D6B2E0',
    'light_gray': '#D3D3D3',
}
DA = [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]


def visualize_rollout_vertices_validation(
    center_vertices: torch.Tensor,   # [G, T, 4, 2]
    other_vertices: torch.Tensor,    # [G, N, T, 4, 2]
    collision_matrix: torch.Tensor,  # [G, T]
    off_road_matrix: torch.Tensor,   # [G, T]
    map_polys: Dict,  # Map objects for visualization
    bounds: int = 80
):
    '''
    Plot vertices for each rollout on the same plot, with different colors for each rollout.
    Time progresses with increasing transparency (alpha).
    If off_road_matrix[g, t] is True (or 1), all time steps >= t for group g use light red.
    If collision_matrix[g, t] is True (or 1), all time steps >= t for group g use sky red.
    Default center color is dark red. Other vehicles keep dark blue.

    Args:
        center_vertices (torch.Tensor): Vertices of the center vehicle rollouts, shape [G, T, 4, 2].
        other_vertices (torch.Tensor): Vertices of other vehicles rollouts, shape [G, N, T, 4, 2].
        collision_matrix (torch.Tensor): Collision matrix, shape [G, T].
        off_road_matrix (torch.Tensor): Off-road matrix, shape [G, T].
        map_polys (Dict): Map polys for visualization, contains polygons of drivable areas.
    '''
    fig, ax = plt.subplots(figsize=(10, 8))
    G, T, _, _ = center_vertices.shape

    # Convert all tensors to numpy (on CPU) once
    center_np = center_vertices.cpu().numpy()          # [G, T, 4, 2]
    other_np = other_vertices.cpu().numpy()            # [G, N, T, 4, 2]
    collision_np = collision_matrix.cpu().numpy().astype(bool)  # [G, T]
    offroad_np = off_road_matrix.cpu().numpy().astype(bool)     # [G, T]

    center_point = center_np[0, 0, 0]

    # 1. Plot center vehicle rollouts with dynamic colors
    for g in range(G):
        for t in range(T):
            vertex = center_np[g, t]  # [4, 2]
            alpha = min(1 - (t / T) + 0.4, 1.0)

            if collision_np[g, t]:
                color = COLORS['purple']
                zorder = 6
            elif offroad_np[g, t]:
                color = COLORS['light_red']
                zorder = 5
            else:
                color = COLORS['dark_red']
                zorder = 4

            FL, RL, RR, FR = vertex

            rect = patches.Polygon(
                [FL, RL, RR, FR],
                closed=True,
                linewidth=2,
                edgecolor=color,
                facecolor=color,
                alpha=alpha,
                zorder=zorder
            )
            ax.add_patch(rect)

    # 2. Plot other agents (static dark blue)
    G = other_np.shape[0]
    N = other_np.shape[1]
    for g in range(G):
        for n in range(N):
            for t in range(T):
                vertex = other_np[g, n, t]  # [4, 2]
                alpha = 1.0 - (t / T)
                color = COLORS['dark_blue']

                FL, RL, RR, FR = vertex

                rect = patches.Polygon(
                    [FL, RL, RR, FR],
                    closed=True,
                    linewidth=2,
                    edgecolor=color,
                    facecolor=color,
                    alpha=alpha,
                    zorder=3
                )
                ax.add_patch(rect)

    # 3. Plot map objects
    drivable_polys = [
        poly
        for poly in map_polys.values()
        if isinstance(poly, Polygon)
    ]

    # Aggregate into a single MultiPolygon to benefit from GEOS preparation
    drivable_multi = MultiPolygon(drivable_polys)
    # Plot the drivable area
    for poly in drivable_multi.geoms:
        if poly.is_valid:
            x, y = poly.exterior.xy
            ax.fill(x, y, color=COLORS['light_gray'], alpha=0.5, label='Drivable Area', zorder=1)

    # Labels, title, limits, and aspect
    ax.set_title('Rollouts on Same Plot')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_xlim(center_point[0] - bounds, center_point[0] + bounds)
    ax.set_ylim(center_point[1] - bounds, center_point[1] + bounds)
    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()

    # Save and close
    plt.savefig('rift/cbv/planning/forward_simulation/traj_eval/test/images/rollout_vertices.png')
    print('[INFO] Rollout vertices plot saved to rollout_vertices.png')
    plt.close()


def visualize_ref_line_validation(
    rollout_center: torch.Tensor, # [G, T, 2]
    rollout_heading: torch.Tensor, # [G, T]
    ref_line_pos: List[torch.Tensor], # List[120, 2]
    ref_line_angle: List[torch.Tensor], # List[120,]
    delta_dis: torch.Tensor, # [G, T]
    delta_angle: torch.Tensor, # [G, T]
    r_idx=0,
    m_idx=10,
    ts_step=1,
    ref_step=2,
    ref_end=40,
):
    G, T, _ = rollout_center.shape  # G: number of rollouts, T: time steps
    R = len(ref_line_pos)
    M = G // R
    g_idx = r_idx * M + m_idx  # global index of the rollout
    # <------------ global to local start ----------->
    origin = rollout_center[0, 0]  # (2,)
    heading = rollout_heading[0, 0]  # ()
    cos_h, sin_h = torch.cos(heading), torch.sin(heading)
    rot_mat = torch.stack((
                torch.stack([ cos_h, -sin_h ]),
                torch.stack([ sin_h,  cos_h ])
            ))  # (2, 2)
    
    rollout_pos = (rollout_center - origin) @ rot_mat  # (G, T, 2) → local coordinates
    rollout_angle = (rollout_heading - heading)  # (G, T)  → local heading
    # <------------ global to local end ------------->

    rollout_pos = rollout_pos.cpu().numpy()  # Convert to numpy for plotting
    rollout_angle = rollout_angle.cpu().numpy()  # Convert to numpy for plotting
    ref_line_pos = [pos.cpu().numpy() for pos in ref_line_pos]  # Convert to numpy
    ref_line_angle = [angle.cpu().numpy() for angle in ref_line_angle]  # Convert to numpy
    delta_dis = delta_dis.cpu().numpy()  # Convert to numpy for plotting
    delta_angle = delta_angle.cpu().numpy()  # Convert to numpy for plotting

    ref_pos = ref_line_pos[r_idx]  # [120, 2]
    ref_angle = ref_line_angle[r_idx]

    ref_orient = np.stack([np.cos(ref_angle), 
                          np.sin(ref_angle)], axis=-1)  # [120, 2]
    traj_pos = rollout_pos[g_idx, :, :]  # [Ts, 2]
    traj_orient = rollout_angle[g_idx, :]  # [Ts,]
    
    closest_idx = np.argmin(np.linalg.norm(
        traj_pos[:, np.newaxis] - ref_pos, axis=-1), axis=-1)  # [Ts]
    closest_pos = ref_pos[closest_idx]  # [Ts, 2]
    closest_orient = ref_orient[closest_idx]  # [Ts, 2]

    plt.figure(figsize=(18, 6))
    
    ax1 = plt.subplot(1, 3, 1)
    
    ax1.scatter(ref_pos[0:ref_end:ref_step, 0], ref_pos[0:ref_end:ref_step, 1], c='gray', s=20, alpha=0.5, label='Reference Points')
    ax1.plot(ref_pos[0:ref_end:ref_step, 0], ref_pos[0:ref_end:ref_step, 1], '--', lw=1, c='gray', alpha=0.5, label='Reference Line')
    
    colors = plt.cm.jet(np.linspace(0, 1, T))
    ax1.scatter(traj_pos[:, 0], traj_pos[:, 1], c=colors, s=30, label='Trajectory')
    
    for t in range(0, T, ts_step):
        ax1.plot([traj_pos[t, 0], closest_pos[t, 0]],
                 [traj_pos[t, 1], closest_pos[t, 1]], 
                 c='orange', alpha=0.5, lw=0.8)
        
    ax1.quiver(ref_pos[0:ref_end:ref_step, 0], ref_pos[0:ref_end:ref_step, 1],
              ref_orient[0:ref_end:ref_step, 0], ref_orient[0:ref_end:ref_step, 1],
              color='gray', scale=15, width=0.003, label='Ref Orientation')

    ax1.quiver(traj_pos[::ts_step, 0], traj_pos[::ts_step, 1],
              np.cos(traj_orient[::ts_step]), np.sin(traj_orient[::ts_step]),
              color=colors[::ts_step], scale=15, width=0.004, label='Traj Orientation')
    
    ax1.set_title(f'Spatial Relationship\n(Index: R index:{r_idx}, M index:{m_idx})')
    ax1.axis('equal')
    ax1.legend(loc='upper right')
    ax1.set_xlim(-5, 35)
    ax1.set_ylim(-20, 20)
    ax1.set_aspect('equal', adjustable='box')
    
    ax2 = plt.subplot(1, 3, 2)
    ax2.plot(delta_dis[g_idx], 'b-o', lw=2, markersize=4, label='Computed Distance')
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Distance (m)')
    ax2.set_title('Distance to Reference Line')
    ax2.grid(True)
    
    ax3 = plt.subplot(1, 3, 3)
    ax3.plot(np.degrees(delta_angle[g_idx]), 'r-o', lw=2, markersize=4, label='Computed Angle')
    ax3.set_xlabel('Time Step')
    ax3.set_ylabel('Angle Difference (deg)')
    ax3.set_title('Orientation Difference')
    ax3.grid(True)
    
    plt.tight_layout()
    plt.savefig('rift/cbv/planning/forward_simulation/traj_eval/test/images/rollout_delta_info.png')
    print('[INFO] Reference line validation saved to rollout_delta_info.png')
    plt.close()


def extract_valid_data(
    data_dict: Dict[str, torch.Tensor],
    valid_R: torch.Tensor,
    valid_N: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """
    Extracts data for valid R indices based on the given trajectory mask.
    Removes all entries corresponding to padded (invalid) R positions.

    Parameters
    ----------
    data_dict : Dict[str, torch.Tensor]
        A dictionary of tensors with keys corresponding to different rollout data.
        The tensors should have shape [R*M, ...] or [R, ...].
    valid_R : torch.Tensor
        A boolean tensor of shape [R, M, T], where True indicates valid data.
    valid_N : torch.Tensor
        A boolean tensor of shape [N], where True indicates valid other agents.

    Returns
    -------
    Dict[str, torch.Tensor]
        A new dictionary where all tensors are filtered to only include valid R entries.
        - For [R*M, ...] tensors: returns [valid_R * M, ...]
        - For [R, ...] tensors: returns [valid_R, ...]
    """
    R = valid_R.shape[0]
    M = valid_R.shape[1]
    N = valid_N.shape[0]

    # Determine valid R indices: keep R where any (M, T) entry is valid
    valid_R_mask = valid_R.view(R, -1).any(dim=1)  # [R]
    valid_R_idx = torch.nonzero(valid_R_mask, as_tuple=False).squeeze(1)  # [valid_R]

    # Prepare output dictionary
    out_dict = {}
    
    for k, v in data_dict.items():
        if v.shape[0] == R * M:
            # Reshape from [R*M, ...] → [R, M, ...]
            v = v.view(R, M, *v.shape[1:])
            # Select only valid R entries
            v = v[valid_R_idx]                                      # [valid_R, M, ...]
            if v.shape[2] == N:
                # If the second dimension is N, we need to keep only valid other agents
                v = v[:, :, valid_N]  # [valid_R, M, valid_N, ...]
            # Reshape back to [valid_R * M, ...]
            out_dict[k] = v.reshape(-1, *v.shape[2:])

        elif v.shape[0] == R:
            # Directly index valid R from [R, ...]
            out_dict[k] = v[valid_R_idx]

        else:
            out_dict[k] = v  # Keep unchanged if shape doesn't match expected
    
    return out_dict


def test_rollout_info(evaluator:TrajEvaluator, batch_data, batch_mask, batch_rollout, PLOT_BATCH_IDX=0):
    '''
    Reimplement the group advantage computation in TrajEvaluator.
    '''
    # get delta_angle, delta_dis in local coord
    delta_dis, delta_angle = get_ref_line_info(batch_data, batch_mask, batch_rollout)  # [B, G, T]

    # check collision between center rollout traj and other vehicles rollout traj
    collision_matrix = get_collision_matrix(batch_rollout, batch_mask)  # [B, G, T]

    # check off road
    off_road_matrix = get_off_road_matrix(batch_data, batch_rollout)  # [B, G, T]

    # batch rollout return 
    batch_rollout_return = evaluator.get_rollout_return(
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

    batch_group_advantage = torch.zeros_like(batch_rollout_return, device=batch_rollout_return.device) # [B, G]
    batch_group_advantage[batch_adv_mask] = ((batch_rollout_return - mean) / std)[batch_adv_mask]      # [B, G]

    # -------------------------- visualize results -------------------------- #
    raw_data = {
        "rollout_center": batch_rollout['center'][PLOT_BATCH_IDX],  # [R*M, T, 2]
        "rollout_heading": batch_rollout['heading'][PLOT_BATCH_IDX],  # [R*M, T]
        "center_vertices": batch_rollout['center_vertices'][PLOT_BATCH_IDX],  # [R*M, T, 4, 2]
        "other_vertices": batch_rollout['others_vertices'][PLOT_BATCH_IDX],  # [R*M, N, T, 4, 2]
        "collision_matrix": collision_matrix[PLOT_BATCH_IDX],  # [R*M, T]
        "off_road_matrix": off_road_matrix[PLOT_BATCH_IDX],  # [R*M, T]
        "delta_dis": delta_dis[PLOT_BATCH_IDX],  # [R*M, T]
        "delta_angle": delta_angle[PLOT_BATCH_IDX],  # [R*M, T]
        "ref_line_pos": batch_data['ref_pos'][PLOT_BATCH_IDX],  # [R, Tref, 2]
        "ref_line_angle": batch_data['ref_ang'][PLOT_BATCH_IDX],  # [R, Tref]
    }
    valid_R = batch_mask["traj"][PLOT_BATCH_IDX]  # [R, M, T]
    valid_N = batch_mask["others_act"][PLOT_BATCH_IDX]  # [N]

    map_polys = batch_data["map_polys"][PLOT_BATCH_IDX]  # Dict
    filtered_data = extract_valid_data(raw_data, valid_R, valid_N)

    # Visualize rollout vertices validation
    visualize_rollout_vertices_validation(
        filtered_data["center_vertices"],
        filtered_data["other_vertices"],
        filtered_data["collision_matrix"],
        filtered_data["off_road_matrix"],
        map_polys,
    )

    # Visualize reference line validation
    visualize_ref_line_validation(
        filtered_data["rollout_center"], filtered_data["rollout_heading"],
        filtered_data["ref_line_pos"], filtered_data["ref_line_angle"], 
        filtered_data["delta_dis"], filtered_data["delta_angle"],
        m_idx=4,
        ts_step=1
    )


if __name__ == '__main__':
    import torch
    import glob
    import os
    import time
    import pickle
    from rift.cbv.planning.forward_simulation.utils.utils import collate_advantage_info
    from omegaconf import OmegaConf, DictConfig

    # Set device
    if not torch.cuda.is_available():
        os.environ["MODEL_DEVICE"] = 'cpu'
        DEVICE = 'cpu'
    else:
        os.environ["MODEL_DEVICE"] = 'cuda:0'
        DEVICE = 'cuda:0'

    DATA_DIR = 'rift/cbv/planning/forward_simulation/traj_eval/test/data/'
    MODEL_DIR = 'rift/cbv/planning/model_ckpt/rift_pluto/rift_plus.ckpt'
    PLOT_BATCH_IDX = 0  # Index of the batch to plot

    cfg: DictConfig = OmegaConf.create({
        "name": "mode_step_tracker",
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
    filename_list = glob.glob(os.path.join(DATA_DIR, 'simdata_Town12*.pkl'))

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

    # Initialize TrajEvaluator
    evaluator = TrajEvaluator(cfg)
    evaluator.set_forward_simulator_model(pluto_model)

    # Forward simulation
    simulation_time_start = time.time()
    batch_rollout = evaluator.forward_simulator.rollout(batch_data, batch_mask)
    simulation_time_end = time.time()
    print(f"[INFO] Forward simulation, time:{simulation_time_end - simulation_time_start:.2f} seconds")

    # Test the evaluator rollout information
    test_rollout_info(evaluator, batch_data, batch_mask, batch_rollout, PLOT_BATCH_IDX)

    
