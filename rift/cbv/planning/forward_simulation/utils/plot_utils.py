#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : plot_utils.py
@Date    : 2025/05/31
'''

import torch
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

from PIL import Image, ImageColor
from pathlib import Path
from shapely import MultiPolygon, Polygon
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from typing import Dict, List, Tuple
from matplotlib import colors as mcolors
from nuplan_plugin.maps.maps_datatypes import SemanticMapLayer
from rift.cbv.planning.forward_simulation.feature_builder.history_feature_builder import CIDX
from rift.gym_carla.visualization.visualize import plot_polyline


# ----------------------------------------------------------------------
# Helper: batch arrow drawing with `ax.quiver`
# ----------------------------------------------------------------------
def _quiver_batch(
    ax,
    pos: np.ndarray,          # [..., 2]
    theta: np.ndarray,        # [...]
    color,                    # str | list[str] | list[tuple]
    alpha=1.0,
    scale: float = 1.5,
    zorder: int = 5,
):
    """
    Draw many arrows at once.

    Parameters
    ----------
    pos   : array_like, shape = (N, 2)
        Arrow starts (x, y).
    theta : array_like, shape = (N,)
        Heading in radians.
    color : str or list
        Matplotlib colour spec (single or per-arrow).
    alpha : float or array_like
        Transparency (single or per-arrow).
    """
    pos   = np.asarray(pos)
    theta = np.asarray(theta).reshape(-1)
    dx, dy = np.cos(theta) * scale, np.sin(theta) * scale

    # Convert colour / alpha to RGBA (one per arrow)
    if isinstance(color, (list, np.ndarray)):
        # per-arrow colours
        if np.isscalar(alpha):
            alpha = np.full(len(color), alpha)
        rgba = [mcolors.to_rgba(c, a) for c, a in zip(color, alpha)]
    else:
        # single colour for all
        rgba = mcolors.to_rgba(color, alpha)

    ax.quiver(
        pos[:, 0], pos[:, 1], dx, dy,
        angles="xy", scale_units="xy", scale=1,
        color=rgba, zorder=zorder,
        width=0.0015
    )


def plot_virtual_step_scenario(
    pluto_data: Dict[str, torch.Tensor],
    pluto_output: Dict[str, torch.Tensor],
    infer_interval: int,
    step: int,
    save_root: Path = Path(
        "rift/cbv/planning/forward_simulation/paradigms/images/virtual_steps")
):
    """Render one (or several) BG batches with virtual trajectories."""

    # ------------------------------------------------------------------
    # Unpack tensors → NumPy
    # ------------------------------------------------------------------
    agent_feature      = pluto_data["agent"]
    map_feature        = pluto_data["map"]
    reference_line     = pluto_data["reference_line"]
    agent_valid_mask = agent_feature["valid_mask"].detach().cpu().numpy()      # [BG, N+1, Th]
    ref_line_valid_mask = reference_line["valid_mask"].detach().cpu().numpy()  # [BG, R, N_ref]

    trajectory = pluto_output["trajectory"].detach().cpu().numpy()
    BG, R, M, T1, C1 = trajectory.shape

    prediction = pluto_output["output_prediction"].detach().cpu().numpy()  # [BG, N, Th, 5]
    _, _, _, C2 = prediction.shape

    save_root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Iterate over BG dimension (you kept the `plot_index != 0` rule)
    # ------------------------------------------------------------------
    for plot_index in range(BG):
        if plot_index % 12 != 0 or step != 1:
            continue

        fig, ax = plt.subplots(figsize=(10, 10))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-50, 50)
        ax.set_ylim(-50, 50)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")

        # --------------------------------------------------------------
        # 1)  Trajectories/Prediction  (still using your own polyline helper)
        # --------------------------------------------------------------
        ref_valid_mask = ref_line_valid_mask[plot_index].any(-1)  # [R]
        traj   = trajectory[plot_index, ref_valid_mask]           # [R_valid, M, T, 6]
        plot_polyline(ax=ax,
                      polylines=traj.reshape(-1, T1, C1),
                      cmap="spring",
                      linewidth=2,
                      alpha=0.3,
                      arrow=False,
                      zorder=10)

        pred_valid_mask = agent_valid_mask[plot_index][1:].any(-1)  # [N]
        pred = prediction[plot_index, pred_valid_mask, :infer_interval]  # [N_valid, Th, 5]
        plot_polyline(ax=ax,
                      polylines=pred.reshape(-1, infer_interval, C2),
                      cmap="winter",
                      linewidth=2,
                      alpha=0.3,
                      arrow=False,
                      zorder=8)

        # --------------------------------------------------------------
        # 2)  Agent arrows
        # --------------------------------------------------------------
        agent_pos   = agent_feature["position"   ][plot_index].cpu().numpy()   # [N, Th, 2]
        agent_theta = agent_feature["heading"    ][plot_index].cpu().numpy()   # [N, Th]
        agent_mask  = agent_feature["valid_mask" ][plot_index].cpu().numpy()   # [N, Th]

        N, Th = agent_pos.shape[:2]
        flat_mask   = agent_mask.reshape(-1)
        pos_flat    = agent_pos.reshape(-1, 2)[flat_mask]
        theta_flat  = agent_theta.reshape(-1)[flat_mask]

        # colour & alpha per arrow
        ego_mask    = np.repeat(np.arange(N) == 0, Th)[flat_mask]
        colours     = np.where(ego_mask, "#A45DB5", "#FF6347")
        timesteps   = np.tile(np.arange(Th), N)[flat_mask]
        alphas      = (timesteps + 1) / Th

        _quiver_batch(ax, pos_flat, theta_flat,
                      colourlist := list(colours), alpha=alphas,
                      zorder=7)

        # --------------------------------------------------------------
        # 3)  Map arrows
        # --------------------------------------------------------------
        # map_point_position: [M, 3, P, 2]
        # valid_mask:         [M, P]
        pos_map   = map_feature["point_position" ][plot_index].cpu().numpy()   # (M, S, P, 2)
        theta_map = map_feature["point_orientation"][plot_index].cpu().numpy() # (M, S, P)
        mask_map  = map_feature["valid_mask"      ][plot_index].cpu().numpy()  # (M, P)

        M_, S, P_, _ = pos_map.shape
        # Broadcast the validity mask over the S dimension
        mask_map_expand = np.repeat(mask_map[:, None, :], S, axis=1)           # (M, S, P)
        mask_flat = mask_map_expand.reshape(-1)

        _quiver_batch(
            ax,
            pos_map.reshape(-1, 2)[mask_flat],
            theta_map.reshape(-1)[mask_flat],
            color="#D3D3D3",
            alpha=1.0,
            zorder=3,
        )

        # --------------------------------------------------------------
        # 4)  Reference-line arrows
        # --------------------------------------------------------------
        ref_pos   = reference_line["position"   ][plot_index].cpu().numpy()    # [R, N_ref, 2]
        ref_theta = reference_line["orientation"][plot_index].cpu().numpy()
        ref_mask  = reference_line["valid_mask" ][plot_index].cpu().numpy()

        _quiver_batch(
            ax,
            ref_pos.reshape(-1, 2)[ref_mask.reshape(-1)],
            ref_theta.reshape(-1)[ref_mask.reshape(-1)],
            color="#D6B2E0",
            alpha=1.0,
            zorder=5,
        )

        # --------------------------------------------------------------
        # 5)  Save & clean-up
        # --------------------------------------------------------------
        fig.tight_layout()
        fig.savefig(save_root /
                    f"virtual_BG{plot_index}_step{step:02d}_scenario.png",
                    dpi=300)
        plt.close(fig)


def filter_valid_R(
    trajectories:    torch.Tensor,   # [R, M, T, 6]
    valid_traj:      torch.Tensor,   # [R, M, T] bool
    rollout_center:  torch.Tensor,   # [R*M, Tr, 2]
    rollout_speed:   torch.Tensor,   # [R*M, Tr]
    rollout_acc:     torch.Tensor,   # [R*M, Tr]
    others_rollout:  torch.Tensor    # [R*M, N, Tr, 5]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Remove R-dimension paddings and synchronously trim rollout tensors.

    Returns
    -------
    trajectories_valid : [R_valid, M, T, 6]
    rollout_center_valid / rollout_speed_valid / rollout_acc_valid
        : [R_valid*M, Tr, ...]
    """

    # 1) Identify valid Rs
    valid_R_mask = valid_traj.flatten(1, 2).any(dim=1)   # [R]
    keep_idx = valid_R_mask.nonzero(as_tuple=True)[0]    # [R_valid]

    if keep_idx.numel() == 0:
        raise RuntimeError("No valid R found after masking.")

    # ---- make sure keep_idx is long & on same device as trajectories ----
    keep_idx = keep_idx.to(dtype=torch.long, device=trajectories.device)

    # 2) Slice trajectories on R
    trajectories_valid = torch.index_select(trajectories, 0, keep_idx)  # [R_valid, M, T, 6]

    # 3) Build flattened (R*M) indices
    R_total, M = trajectories.shape[:2]
    expand_M   = torch.arange(M, device=trajectories.device, dtype=torch.long)   # [M]
    keep_g_idx = (keep_idx.unsqueeze(1) * M + expand_M).reshape(-1)              # [R_valid*M]

    # ---- move keep_g_idx to rollout_* device & long dtype ----
    rollout_device = rollout_center.device
    keep_g_idx = keep_g_idx.to(dtype=torch.long, device=rollout_device)

    # 4) Slice rollout tensors
    rollout_center_valid = torch.index_select(rollout_center, 0, keep_g_idx)
    rollout_speed_valid  = torch.index_select(rollout_speed,  0, keep_g_idx)
    rollout_acc_valid    = torch.index_select(rollout_acc,    0, keep_g_idx)
    others_rollout_valid = torch.index_select(others_rollout, 0, keep_g_idx)

    return trajectories_valid, rollout_center_valid, rollout_speed_valid, rollout_acc_valid, others_rollout_valid


def apply_color_overlay(img: Image.Image, hex_color: str, alpha: float = 0.5, global_alpha: float = 1.0) -> Image.Image:
    """
    Apply color overlay only on non-transparent regions of the image and scale global alpha.

    Parameters:
    -----------
    img : PIL.Image.Image
        Input RGBA image.
    hex_color : str
        Color in hex format, e.g., "#FF0000".
    alpha : float
        Blend factor for color overlay.
    global_alpha : float
        Additional global transparency multiplier.

    Returns:
    --------
    PIL.Image.Image
        RGBA image with applied color and transparency.
    """
    img = img.convert("RGBA")
    overlay_rgb = ImageColor.getrgb(hex_color)
    data = np.array(img)

    overlay = np.zeros_like(data)
    overlay[..., :3] = overlay_rgb
    overlay[..., 3] = 0  # leave alpha channel for image intact

    mask = data[..., 3] > 0
    data[mask, :3] = (1 - alpha) * data[mask, :3] + alpha * overlay[mask, :3]

    data[..., 3] = (data[..., 3].astype(np.float32) * global_alpha).astype(np.uint8)

    return Image.fromarray(data, 'RGBA')


class ForwardSimPlotter():
    def __init__(self):
        self.save_dir = Path('rift/cbv/planning/forward_simulation/paradigms/images')
        self.save_dir.mkdir(parents=True, exist_ok=True)
        mpl.rcParams["font.family"] = "Times New Roman"
        # Load the car icon image
        self.car_img = Image.open('rift/cbv/planning/forward_simulation/paradigms/images/car_icon.png').convert("RGBA")

    def draw_vehicle_sequence(
        self,
        ax,
        features: np.ndarray,
        base_color: str = "#2878B5",
        zoom: float = 0.05,
        interval: int = 8,
        alpha_start: float = 0.2,
        alpha_end: float = 1.0,
        overlay_alpha: float = 0.7,
        zorder=5
    ):
        """
        Draw a vehicle history sequence using rotated colored images.

        Parameters:
        -----------
        ax : matplotlib.axes.Axes
            Target axes to draw on.
        states : list
            List of vehicle states with .center.array and .center.heading.
        base_color : str
            Hex color code used to tint the vehicle image.
        zoom : float
            Image zoom level.
        interval : int
            Draw one every N frames.
        alpha_start : float
            Initial transparency.
        alpha_end : float
            Final transparency.
        overlay_alpha : float
            Color overlay blending strength (0-1).
        zorder : int
            Z-order for layering the images.

        """

        T = len(features)
        if T == 0:
            return

        # indices: e.g. T-1, T-1-interval, …
        idx_sample = list(range(T - 1, -1, -interval))
        idx_sample.reverse()                     # draw oldest → newest

        for idx in idx_sample:
            s = features[idx]
            if s is None:
                continue

            pos = s[:2]
            heading_deg = np.degrees(s[2])

            # alpha interpolation (0 ⇒ alpha_start, T-1 ⇒ alpha_end)
            ratio = idx / (T - 1) if T > 1 else 0.0
            alpha = alpha_start + (alpha_end - alpha_start) * ratio

            # tint, rotate, place
            img_colored = apply_color_overlay(
                self.car_img, base_color, alpha=overlay_alpha, global_alpha=alpha
            )
            img_rotated = img_colored.rotate(heading_deg, expand=True)
            image_np = np.asarray(img_rotated)

            ab = AnnotationBbox(OffsetImage(image_np, zoom=zoom), pos,
                                frameon=False, zorder=zorder)
            ax.add_artist(ab)

    def plot_scenario(self,
        tracker_name: str,
        ref_traj: np.ndarray,                 # [G, T, 2]
        center_history_features: np.ndarray,  # [Th, C1]
        others_history_features: np.ndarray,  # [Th, N, C2]
        others_rollout: np.ndarray,           # [G, N, Tr, 5]
        map_polys: Dict,
        color_center='#BEB8DC', color_other='#82B0D2',
        half_width: float = 40.0,
        half_height: float = 40.0,
        figsize=(8, 4),
    ):
        """
        Plot the scenario with history polygons and reference trajectories.
        """
        fig, ax = plt.subplots(figsize=figsize)
        # Center vehicle
        self.draw_vehicle_sequence(
            ax,
            center_history_features,
            base_color=color_center,
            zorder=8
        )

        others_features = others_history_features.transpose(1, 0, 2)  # [Th, N, C2] to [N, Th, C2]
        # Other vehicles (each can have different color)
        for history_features in others_features:
            self.draw_vehicle_sequence(
                ax,
                history_features,
                base_color=color_other,
                zorder=5
            )

        # 3. Reference trajectories
        plot_polyline(ax=ax, polylines=ref_traj, cmap='spring', linewidth=2, alpha=0.3, arrow=False, zorder=9)

        # 4. Draw others rollout trajectories
        ego_center = center_history_features[-1, CIDX["rear_x"]:CIDX["rear_y"] + 1]  # [2]
        others_traj = others_rollout[..., :2]  # [G, N, T, 2]
        for traj in others_traj:
            plot_polyline(
                ax=ax,
                polylines=traj,  # [N, T, 2]
                cmap='Blues',
                reverse=True,
                linewidth=2,
                alpha=0.9,
                arrow=False,
                zorder=4
            )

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
                ax.fill(x, y, color='#D3D3D3', alpha=0.5, label='Drivable Area', zorder=1)

        ax.set_xlim(ego_center[0] - half_width -10, ego_center[0] + half_width -10)
        ax.set_ylim(ego_center[1] - half_height + 15, ego_center[1] + half_height + 15)
        
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ['top', 'left','right', 'bottom']:
            ax.spines[spine].set_visible(False)
        # for spine in ['top', 'left','right', 'bottom']:
        #     ax.spines[spine].set_linewidth(0.8)
        #     ax.spines[spine].set_color("0.5")

        fig.tight_layout()
        out_path = self.save_dir / f"{tracker_name}_scenario.png"
        fig.savefig(out_path, dpi=500)
        plt.close(fig)
        print(f"[INFO] Scenario Figure saved to {out_path.resolve()}")

    def plot_forward_simulation(self,
        tracker_name: str,
        speeds: np.ndarray,  # shape: (G, S)
        accs: np.ndarray,    # shape: (G, S)
        time_idx: np.ndarray,  # shape: (S,)
        ref_traj: np.ndarray,  # shape: (G, T, 3) where G is number of groups, T is time steps
        roll_xy: np.ndarray,  # shape: (G, S, 2) where S is number of steps in rollout
        colors: List[str],  # list of colors for each group
        group_num: int,  # number of groups
        y_gap: float = 2.0,  # vertical gap between groups
    ):
        """
        This method is a placeholder for plotting reference and rollout trajectories.
        It should be implemented in subclasses or extended as needed.
        """
        fig, (ax_traj, ax_speed, ax_acc) = plt.subplots(
            1, 3, figsize=(9, 3), sharex=False, sharey=False
        )

        for g in range(group_num):
            color = colors[g]
            y_offset = (g - (group_num - 1) / 2.0) * y_gap

            # Plot reference trajectory (dashed)
            ax_traj.plot(
                ref_traj[g, :, 0],
                ref_traj[g, :, 1] + y_offset,
                linestyle="--",
                linewidth=2.2,
                color=color,
                alpha=0.6,
                label="Reference" if g == 0 else None,
            )

            ax_traj.plot(
                roll_xy[g, :, 0],
                roll_xy[g, :, 1] + y_offset,
                linestyle="-",
                linewidth=1,
                color=color,
                alpha=0.8,
                label="Rollout" if g == 0 else None
            )

            # Mark the endpoint of the rollout
            ax_traj.plot(
                roll_xy[g, -1, 0],
                roll_xy[g, -1, 1] + y_offset,
                marker="<",
                markersize=3,
                color=color,
            )

        ax_traj.set_xlabel("Forward (m)")
        ax_traj.set_ylabel("Lateral (m)")
        ax_traj.set_xticks([])
        ax_traj.set_yticks([])

        for spine in ['top', 'right']:
            ax_traj.spines[spine].set_visible(False)
        for spine in ['left', 'bottom']:
            ax_traj.spines[spine].set_linewidth(0.8)
            ax_traj.spines[spine].set_color("0.5")

        ax_traj.grid(True, linestyle=":", alpha=0.4)

        leg = ax_traj.legend(fontsize=8, loc="lower left", frameon=True)
        leg.get_frame().set_alpha(0.5)
        
        # Plot speed and acceleration
        for g in range(group_num):
            ax_speed.plot(time_idx, speeds[g], color=colors[g], linewidth=2)
        ax_speed.set_xlabel("Step index")
        ax_speed.set_ylabel("Velocity (m/s)")
        ax_speed.grid(True, linestyle=":")

        for g in range(group_num):
            ax_acc.plot(time_idx, accs[g], color=colors[g], linewidth=2)
        ax_acc.set_xlabel("Step index")
        ax_acc.set_ylabel("Acceleration (m/s²)")
        ax_acc.grid(True, linestyle=":")

        fig.tight_layout()

        out_path = self.save_dir / f"{tracker_name}_tracking.png"
        fig.savefig(out_path, dpi=500, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] Tracking Figure saved to {out_path.resolve()}")

    def plot_forward_simulation_traj(self,
        tracker_name: str,
        ref_traj: np.ndarray,  # shape: (G, T, 3) where G is number of groups, T is time steps
        roll_xy: np.ndarray,  # shape: (G, S, 2) where S is number of steps in rollout
        colors: List[str],  # list of colors for each group
        group_num: int,  # number of groups
        y_gap: float = 2.0,  # vertical gap between groups
    ):
        """
        This method is a placeholder for plotting reference and rollout trajectories.
        It should be implemented in subclasses or extended as needed.
        """
        fig, ax_traj = plt.subplots(figsize=(5, 5))

        for g in range(group_num):
            color = colors[g]
            y_offset = (g - (group_num - 1) / 2.0) * y_gap

            # Plot reference trajectory (dashed)
            ax_traj.plot(
                ref_traj[g, :, 0],
                ref_traj[g, :, 1] + y_offset,
                linestyle="--",
                linewidth=4,
                color=color,
                alpha=0.6,
                label="Reference" if g == 0 else None,
            )

            ax_traj.plot(
                roll_xy[g, :, 0],
                roll_xy[g, :, 1] + y_offset,
                linestyle="-",
                linewidth=2,
                color=color,
                alpha=0.8,
                label="Rollout" if g == 0 else None
            )

            # Mark the endpoint of the rollout
            ax_traj.plot(
                roll_xy[g, -1, 0],
                roll_xy[g, -1, 1] + y_offset,
                marker="<",
                markersize=6,
                color=color,
            )

        ax_traj.set_xlabel("Longitudinal", fontsize=20)
        ax_traj.set_ylabel("Lateral", fontsize=20)
        ax_traj.set_xticks([])
        ax_traj.set_yticks([])

        for spine in ['top', 'right']:
            ax_traj.spines[spine].set_visible(False)
        for spine in ['left', 'bottom']:
            ax_traj.spines[spine].set_linewidth(0.8)
            ax_traj.spines[spine].set_color("0.5")

        ax_traj.grid(True, linestyle=":", alpha=0.4)

        leg = ax_traj.legend(fontsize=16, loc="upper left", frameon=True)
        leg.get_frame().set_alpha(0.5)
        
        fig.tight_layout()

        out_path = self.save_dir / f"{tracker_name}_tracking_traj.png"
        fig.savefig(out_path, dpi=500, bbox_inches="tight")
        plt.close(fig)
        print(f"[INFO] Traj Tracking Figure saved to {out_path.resolve()}")

    def plot_forward_simulation_results(
        self,
        batch_data,
        batch_rollout,
        batch_mask,
        plot_batch_idx: int,
        tracker_name: str,
    ):
        # === 1. Extract relevant data from the selected batch ===
        padded_traj = batch_data["traj"][plot_batch_idx]                       # [R, M, T, 6]
        valid_traj = batch_mask["traj"][plot_batch_idx]                        # [R, M, T]

        center_hist_feats = batch_data["center_hist_feats"][plot_batch_idx]   # [Th, C1]
        others_hist_feats = batch_data["others_hist_feats"][plot_batch_idx]   # [Th, N, C2]
        valid_others = batch_mask["others_hist_feats"][plot_batch_idx]        # [Th, N]
        others_hist_feats = others_hist_feats[:, valid_others.any(0)]         # [Th, N_valid, C2]

        rollout_center = batch_rollout["center"][plot_batch_idx]              # [R*M, Tr, 2]
        rollout_speed = batch_rollout["speed"][plot_batch_idx]                # [R*M, Tr]
        rollout_acc = batch_rollout["acceleration"][plot_batch_idx]           # [R*M, Tr]
        others_rollout = batch_rollout["others_rollout"][plot_batch_idx]      # [R*M, N, Tr, 5]

        map_polys = batch_data['map_polys'][plot_batch_idx]

        # === 2. Filter out invalid R entries based on the mask ===
        traj, rollout_center, rollout_speed, rollout_acc, others_rollout = filter_valid_R(
            padded_traj, valid_traj, rollout_center, rollout_speed, rollout_acc, others_rollout,
        )

        # === 3. Construct reference trajectories [R, M, T, 6] → [G, T, 3] with heading ===
        heading = torch.atan2(traj[..., 3], traj[..., 2])                     # [R, M, T]
        ref_traj = torch.cat([traj[..., :2], heading.unsqueeze(-1)], dim=-1) # [R, M, T, 3]

        R, M, T, _ = ref_traj.shape
        G = R * M
        ref_traj = ref_traj.view(G, T, 3)  # reshape to [G, T, 3]

        # === 4. Align each trajectory: move start point to origin, then rotate and translate ===
        start_xy = ref_traj[:, 0, :2].clone()                          # [G, 2]
        ref_traj[..., :2] -= start_xy.unsqueeze(1)                    # translate to origin

        # Get ego vehicle's position and heading at current timestep
        ego_xy = center_hist_feats[-1, CIDX["rear_x"]:CIDX["rear_y"] + 1]  # [2]
        ego_h = center_hist_feats[-1, CIDX["rear_h"]]                        # scalar

        # Construct rotation matrix (clockwise, world-frame alignment)
        cos_h = torch.cos(ego_h)
        sin_h = torch.sin(ego_h)
        rot = torch.stack([torch.stack([cos_h, sin_h]), torch.stack([-sin_h, cos_h])])  # [2, 2]

        # Apply rotation and translation to align with global coordinates
        ref_traj_xy = torch.matmul(ref_traj[..., :2], rot) + ego_xy          # [G, T, 2]
        ref_traj_h = ref_traj[..., 2] + ego_h                                # [G, T]
        ref_traj = torch.cat([ref_traj_xy, ref_traj_h.unsqueeze(-1)], dim=-1)  # [G, T, 3]

        # === 5. Convert all tensors to NumPy for visualization ===
        ref_traj_np = ref_traj.cpu().numpy()
        rollout_center_np = rollout_center.cpu().numpy()
        rollout_speed_np = rollout_speed.cpu().numpy()
        rollout_acc_np = rollout_acc.cpu().numpy()
        others_rollout_np = others_rollout.cpu().numpy()
        center_hist_feats_np = center_hist_feats.cpu().numpy()
        others_hist_feats_np = others_hist_feats.cpu().numpy()

        time_idx = np.arange(rollout_center_np.shape[1])

        # ----------------------------------------
        # Set up the figure with three axes
        # ----------------------------------------
        # colors = sns.color_palette("hls", G)
        def create_24_colors():
            cmap_blues = plt.get_cmap("Blues")
            cmap_reds  = plt.get_cmap("Oranges")

            # 在 [0.2, 0.8] sample 12 levels
            levels = np.linspace(0.8, 0.2, 12)  # from dark to light

            blues = [cmap_blues(l) for l in levels]
            reds  = [cmap_reds(l)  for l in levels]

            return blues + reds

        colors = create_24_colors()
        # Plot the scenario with history polygons and reference trajectories
        self.plot_scenario(tracker_name, ref_traj_np[..., :2], center_hist_feats_np, others_hist_feats_np, others_rollout_np, map_polys)

        # Plot the reference and rollout trajectories
        self.plot_forward_simulation(
            tracker_name=tracker_name,
            speeds=rollout_speed_np,
            accs=rollout_acc_np,
            time_idx=time_idx,
            ref_traj=ref_traj_np,
            roll_xy=rollout_center_np,
            colors=colors,
            group_num=G,
        )

        # plot the trajectory scenario again
        self.plot_forward_simulation_traj(
            tracker_name=tracker_name,
            ref_traj=ref_traj_np,
            roll_xy=rollout_center_np,
            colors=colors,
            group_num=G,
        )