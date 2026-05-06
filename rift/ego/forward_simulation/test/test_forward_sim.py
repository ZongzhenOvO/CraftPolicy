#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Visualize forward-simulation rollouts from an ego rollout snapshot."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence
from time import perf_counter

import matplotlib

matplotlib.use("Agg")  # headless-friendly backend
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import torch
from omegaconf import OmegaConf
from shapely import MultiPolygon, Polygon

from rift.ego.forward_simulation.traj_eval.traj_evaluator import TrajEvaluator
from rift.ego.forward_simulation.utils.adv_utils import EGO_IDX, OTHERS_IDX
from rift.ego.forward_simulation.utils.utils import collate_advantage_info, move_dict_to_device
from rift.gym_carla.buffer.ego_rollout_buffer import (
	EgoRolloutBuffer,
	FrozenEgoRolloutBuffer,
)


def _resolve_snapshot_path(path_like: str, index: int = 0) -> Path:
	path = Path(path_like)
	if path.is_dir():
		candidates = sorted(path.glob("*.pkl"))
		if not candidates:
			candidates = sorted(path.glob("*.pkl.used"))
		if not candidates:
			raise FileNotFoundError(f"No snapshot found under {path}")
		if not (-len(candidates) <= index < len(candidates)):
			raise IndexError(
				f"snapshot-index {index} out of range for {len(candidates)} candidates under {path}"
			)
		path = candidates[index]

	while path.suffix == ".used":
		path = path.with_suffix("")

	if path.suffix != ".pkl":
		raise ValueError(f"Snapshot must be a .pkl file, got {path}")

	if not path.exists():
		raise FileNotFoundError(f"Snapshot {path} does not exist")

	return path


def _load_ego_config(config_path: Path, route_name:str, ego_fine_tuner: str, cbv_policy: str, seed: int, buffer_capacity: int, train_repetitions: int=1) -> Dict:
	cfg = OmegaConf.load(config_path)
	cfg = OmegaConf.to_container(cfg, resolve=True)
	cfg.setdefault("ego_fine_tuner", ego_fine_tuner)
	cfg.setdefault("cbv_policy_name", cbv_policy)
	cfg.setdefault("seed", seed)
	cfg["ego_fine_tuner"] = ego_fine_tuner
	cfg["cbv_policy_name"] = cbv_policy
	cfg["route_name"] = route_name
	cfg["train_repetitions"] = train_repetitions
	cfg["seed"] = seed
	cfg["buffer_capacity"] = buffer_capacity
	if "data_keys" not in cfg or not cfg["data_keys"]:
		raise KeyError("ego config must define data_keys")
	return cfg


def _restore_buffer(frozen: FrozenEgoRolloutBuffer, ego_config: Dict) -> EgoRolloutBuffer:
	buffer = EgoRolloutBuffer(mode="analysis", ego_config=ego_config)
	buffer.buffer_capacity = max(frozen.buffer_capacity, frozen.buffer_pos)
	buffer.buffer_pos = frozen.buffer_pos
	buffer.buffer_full = frozen.buffer_full
	buffer.buffer_data = {
		key: deque(data)
		for key, data in frozen.buffer_data.items()
	}
	return buffer


def _even_sample_indices(total: int, limit: int) -> np.ndarray:
	"""Evenly sample up to `limit` indices without biasing endpoints."""
	limit = max(1, limit)
	if total <= limit:
		return np.arange(total)
	return np.linspace(0, total - 1, num=limit, endpoint=False, dtype=int)


@torch.inference_mode()
def _simulate_batch(
	traj_eval: TrajEvaluator,
	ego_status_batch: Sequence[Dict],
	adv_batch: Sequence[Dict],
	device: torch.device,
) -> Dict:
	batch_data, batch_mask = collate_advantage_info(
		batch_ego_status=ego_status_batch,
		batch_trajectories=[info["trajectories"] for info in adv_batch],
		batch_logits=[info["logits"] for info in adv_batch],
		batch_global_route=[info["global_route"] for info in adv_batch],
		batch_ego_state=[info["ego_state"] for info in adv_batch],
		batch_others_states=[info["others_states"] for info in adv_batch],
		batch_others_actions=[info["others_actions"] for info in adv_batch],
		batch_map_polygons=[info["map_polygons"] for info in adv_batch],
	)
	traj_eval.set_device(device)
	batch_data = move_dict_to_device(batch_data, device)
	batch_mask = move_dict_to_device(batch_mask, device)

	batch_rollout = traj_eval.forward_simulator.rollout(batch_data, batch_mask)
	reward_inputs = traj_eval.return_model.build_reward_inputs(batch_data, batch_mask, batch_rollout)

	rollout_return = traj_eval.return_model.get_rollout_return(**reward_inputs)

	traj_mask = batch_mask["traj"][..., 0]
	valid_cnt = traj_mask.sum(dim=1, keepdim=True).clamp(min=1)
	valid_returns = rollout_return.masked_fill(~traj_mask, 0.0)
	mean = valid_returns.sum(dim=1, keepdim=True) / valid_cnt
	diff = (rollout_return - mean).masked_fill(~traj_mask, 0.0)
	std = diff.pow(2).sum(dim=1, keepdim=True) / valid_cnt
	std = std.sqrt().clamp(min=1e-8)
	group_advantage = torch.zeros_like(rollout_return)
	group_advantage[traj_mask] = ((rollout_return - mean) / std)[traj_mask]

	ego_group_return = [rollout_return[b, traj_mask[b]].detach().cpu() for b in range(len(adv_batch))]
	ego_group_advantage = [group_advantage[b, traj_mask[b]].detach().cpu() for b in range(len(adv_batch))]
	ego_group_valid_mask = [torch.ones_like(ret, dtype=torch.bool) for ret in ego_group_return]

	adv_dict = {
		"ego_group_return": ego_group_return,
		"ego_group_advantage": ego_group_advantage,
		"ego_group_valid_mask": ego_group_valid_mask,
	}

	extras_dict = {
		"batch_rollout": batch_rollout,
		"rollout_return": rollout_return,
		"batch_mask": batch_mask,
	}

	extras_dict.update(reward_inputs)

	return {
		"adv": adv_dict,
		"extras": extras_dict,
	}


def _evaluate_buffer(
	buffer: EgoRolloutBuffer,
	traj_eval: TrajEvaluator,
	device: torch.device,
	scenario_index: int,
) -> Dict:
	observations = list(buffer.get_key_data("ego_obs"))
	if not observations:
		raise RuntimeError("Buffer is empty; cannot run visualization")
	if scenario_index >= len(observations):
		raise IndexError(f"scenario_index {scenario_index} exceeds buffer length {len(observations)}")

	obs = observations[scenario_index]
	adv_info = obs["adv_info"]
	ego_status = obs["ego_status"]
	result = _simulate_batch(traj_eval, [ego_status], [adv_info], device)

	extras = result["extras"]
	selected_payload = {
		"adv_info": adv_info,
		"rollout": {k: v[0].detach().cpu() for k, v in extras["batch_rollout"].items()},
		"collision": extras["collision_matrix"][0].detach().cpu(),
		"off_road": extras["off_road_matrix"][0].detach().cpu(),
		"off_global_route": extras["off_global_route_matrix"][0].detach().cpu(),
		"delta_progress": extras["delta_progress_matrix"][0].detach().cpu(),
		"global_dev_ratio": extras["global_dev_ratio_matrix"][0].detach().cpu(),
		"center_dev_ratio": extras["center_dev_ratio_matrix"][0].detach().cpu(),
		"heading_dev_ratio": extras["heading_dev_ratio_matrix"][0].detach().cpu(),
		"opposite_lane": extras["opposite_lane_matrix"][0].detach().cpu(),
		"emergency_lane": extras["emergency_lane_matrix"][0].detach().cpu(),
		"red_light_dev": extras["red_light_dev_matrix"][0].detach().cpu(),
		"stop_sign_dev": extras["stop_sign_dev_matrix"][0].detach().cpu(),
		"returns": extras["rollout_return"][0].detach().cpu(),
		"traj_mask": extras["batch_mask"]["traj"][0].detach().cpu(),
	}

	return selected_payload


def benchmark_max_bg_per_chunk(
	args: argparse.Namespace,
) -> None:
	"""Benchmark max_bg_per_chunk settings on a snapshot with large G (e.g., 256)."""
	snapshot_path = _resolve_snapshot_path(args.snapshot, args.snapshot_index)
	frozen = FrozenEgoRolloutBuffer.from_disk(snapshot_path.as_posix())
	ego_config = _load_ego_config(
		Path(args.ego_config),
		route_name = args.route_name,
		ego_fine_tuner=args.ego_fine_tuner,
		cbv_policy=args.cbv_policy_name,
		seed=args.seed,
		buffer_capacity=frozen.buffer_capacity,
	)
	buffer = _restore_buffer(frozen, ego_config)

	data_cfg = OmegaConf.load(args.datamodule_config)
	if "fwd_sim" not in data_cfg:
		raise KeyError("datamodule config must define fwd_sim block")

	traj_eval = TrajEvaluator(data_cfg.fwd_sim)
	device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

	adv_infos = [obs["adv_info"] for obs in buffer.get_key_data("ego_obs")]
	ego_status = [obs["ego_status"] for obs in buffer.get_key_data("ego_obs")]

	limit = args.benchmark_limit if args.benchmark_limit is not None else len(adv_infos)
	adv_infos = adv_infos[:limit]
	ego_status = ego_status[:limit]

	if not adv_infos:
		raise RuntimeError("Buffer is empty; cannot run benchmark")

	max_bg_values = [int(x) for x in args.benchmark_max_bg_per_chunk.split(",") if x.strip()]
	if not max_bg_values:
		raise ValueError("benchmark_max_bg_per_chunk must provide at least one integer")

	batch_trajectories = [info["trajectories"] for info in adv_infos]
	batch_logits = [info["logits"] for info in adv_infos]
	batch_global_route = [info["global_route"] for info in adv_infos]
	batch_ego_state = [info["ego_state"] for info in adv_infos]
	batch_others_states = [info["others_states"] for info in adv_infos]
	batch_others_actions = [info["others_actions"] for info in adv_infos]
	batch_map_polygons = [info["map_polygons"] for info in adv_infos]

	print(f"[BENCH] Using device={device}, samples={len(adv_infos)}, G={batch_trajectories[0].shape[0]}")
	results = []

	for val in max_bg_values:
		if device.type == "cuda":
			torch.cuda.empty_cache()
			torch.cuda.reset_peak_memory_stats(device)
			start = perf_counter()
			traj_eval.get_group_advantage(
				batch_ego_status=ego_status,
				batch_trajectories=batch_trajectories,
				batch_logits=batch_logits,
				batch_global_route=batch_global_route,
				batch_ego_state=batch_ego_state,
				batch_others_states=batch_others_states,
				batch_others_actions=batch_others_actions,
				batch_map_polygons=batch_map_polygons,
				device=device,
				max_bg_per_chunk=val,
			)
			torch.cuda.synchronize(device)
			elapsed = perf_counter() - start
			peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
		else:
			start = perf_counter()
			traj_eval.get_group_advantage(
				batch_ego_status=ego_status,
				batch_trajectories=batch_trajectories,
				batch_logits=batch_logits,
				batch_global_route=batch_global_route,
				batch_ego_state=batch_ego_state,
				batch_others_states=batch_others_states,
				batch_others_actions=batch_others_actions,
				batch_map_polygons=batch_map_polygons,
				device=device,
				max_bg_per_chunk=val,
			)
			elapsed = perf_counter() - start
			peak_mb = None

		results.append((val, elapsed, peak_mb))
		if device.type == "cuda":
			torch.cuda.empty_cache()

	print("[BENCH] max_bg_per_chunk	elapsed_sec	peak_mem_MB")
	for val, elapsed, peak in results:
		peak_str = f"{peak:.1f}" if peak is not None else "N/A"
		print(f"[BENCH] {val}\t{elapsed:.3f}\t{peak_str}")


def _plot_summary(
	ref_traj: np.ndarray,
	rollout_xy: np.ndarray,
	ego_vertices: np.ndarray,
	others_rollout: np.ndarray,
	others_vertices: np.ndarray,
	global_route: np.ndarray,
	delta_progress: np.ndarray,
	global_dev_ratio: np.ndarray,
	center_dev_ratio: np.ndarray,
	heading_dev_ratio: np.ndarray,
	opposite_lane: np.ndarray,
	collision: np.ndarray,
	off_road: np.ndarray,
	emergency_lane: np.ndarray,
	off_global_route: np.ndarray,
	returns: np.ndarray,
	red_light_dev: np.ndarray,
	stop_sign_dev: np.ndarray,
	map_polys: Dict,
	output_dir: Path,
	tracker_name: str,
	scenario_index: int,
	snapshot_index: int,
	sample_count: int,
	collision_horizon: int = 15
):
	output_dir.mkdir(parents=True, exist_ok=True)
	total_groups = ref_traj.shape[0]
	indices = _even_sample_indices(total_groups, sample_count)

	ref_traj = ref_traj[indices]
	rollout_xy = rollout_xy[indices]
	if ego_vertices.size > 0:
		ego_vertices = ego_vertices[indices]
	if others_rollout.size > 0:
		others_rollout = others_rollout[indices]
	if others_vertices.size > 0:
		others_vertices = others_vertices[indices]
	delta_progress = delta_progress[indices]
	global_dev_ratio = global_dev_ratio[indices]
	center_dev_ratio = center_dev_ratio[indices]
	heading_dev_ratio = heading_dev_ratio[indices]
	opposite_lane = opposite_lane[indices]
	collision = collision[indices]
	off_road = off_road[indices]
	emergency_lane = emergency_lane[indices]
	off_global_route = off_global_route[indices]
	returns = returns[indices]
	red_light_dev = red_light_dev[indices]
	stop_sign_dev = stop_sign_dev[indices]
	group_num = ref_traj.shape[0]
	# collision now may be shape [G] without time; normalize for plotting
	if collision.ndim == 1:
		collision_plot = collision[:, None]
		collision_time_dim = None
	else:
		collision_plot = collision
		collision_time_dim = collision.shape[1]

	def _as_heatmap(arr: np.ndarray) -> np.ndarray:
		if arr.ndim == 0:
			return arr[None, None]
		if arr.ndim == 1:
			return arr[:, None]
		return arr
	ego_colors = matplotlib.colormaps.get_cmap("tab20")
	others_color = "#B528AE"

	def _plot_line_with_arrows(ax, xy, color, linewidth, label=None, linestyle="-", alpha=1.0, zorder=3):
		n = xy.shape[0]
		if n == 0:
			return
		# Draw main line up to the penultimate point to avoid extra segment beyond arrow
		line_label = label
		ax.plot(
			xy[: max(n - 1, 1), 0],
			xy[: max(n - 1, 1), 1],
			linestyle=linestyle,
			linewidth=linewidth,
			color=color,
			alpha=alpha,
			label=line_label,
			zorder=zorder,
		)
		if n < 2:
			return
		# Single arrow on the final segment with capped length
		dx, dy = xy[-1] - xy[-2]
		norm = float(np.hypot(dx, dy))
		if norm < 1e-6:
			return
		arrow_len = min(2.0, norm)  # shorten arrows to fixed length (meters)
		scale = arrow_len / norm
		start_x = xy[-1, 0] - dx * scale
		start_y = xy[-1, 1] - dy * scale
		ax.annotate(
			"",
			xy=(xy[-1, 0], xy[-1, 1]),
			xytext=(start_x, start_y),
			arrowprops=dict(arrowstyle="->", color=color, lw=max(1.0, linewidth * 1.0), alpha=alpha, shrinkA=0, shrinkB=0),
			zorder=zorder + 0.2,
		)

	fig = plt.figure(figsize=(22, 12))
	gs = fig.add_gridspec(
		5,
		4,
		width_ratios=[5.5, 1.1, 1.1, 1.1],
		height_ratios=[1.05, 1.0, 1.0, 1.0, 1.0],
		wspace=0.35,
		hspace=0.55,
	)
	ax_traj = fig.add_subplot(gs[:, 0])
	right_gs = gs[:, 1:].subgridspec(5, 3, hspace=0.6, wspace=0.28)
	ax_bar = fig.add_subplot(right_gs[0, :])
	ax_coll = fig.add_subplot(right_gs[1, 0])
	ax_off_global = fig.add_subplot(right_gs[1, 1])
	ax_off_road = fig.add_subplot(right_gs[1, 2])
	ax_delta = fig.add_subplot(right_gs[2, 0])
	ax_global = fig.add_subplot(right_gs[2, 1])
	ax_center = fig.add_subplot(right_gs[2, 2])
	ax_heading = fig.add_subplot(right_gs[3, 0])
	ax_opposite = fig.add_subplot(right_gs[3, 1])
	ax_emergency = fig.add_subplot(right_gs[3, 2])
	ax_red = fig.add_subplot(right_gs[4, 0])
	ax_stop = fig.add_subplot(right_gs[4, 1])
	ax_blank = fig.add_subplot(right_gs[4, 2])
	ax_blank.axis("off")

	def _heatmap(ax, data, title, cmap, vmin=None, vmax=None):
		img = ax.imshow(
			data,
			aspect="auto",
			interpolation="nearest",
			cmap=cmap,
			vmin=vmin,
			vmax=vmax,
		)
		ax.set_title(title)
		ax.set_xlabel("Step")
		ax.set_ylabel("Group")
		fig.colorbar(img, ax=ax, fraction=0.6, pad=0.1)
		return img

	drivable_multi = None
	if map_polys:
		drivable_polys = []
		drivable_colors = []
		for obj in map_polys.values():
			poly = obj["polygon"]
			in_global_route = obj["global_route_lane"]
			if isinstance(poly, Polygon):
				drivable_polys.append(poly)
				drivable_colors.append("#C9D39C" if in_global_route else "#D3D3D3")
		if drivable_polys:
			try:
				drivable_multi = MultiPolygon(drivable_polys)
			except Exception:
				drivable_multi = None
			if drivable_multi is not None:
				label_added = False
				# Fill each polygon with its corresponding road color to reflect in-route vs. out-of-route lanes.
				for poly, road_color in zip(drivable_multi.geoms, drivable_colors):
					if poly.is_valid:
						x, y = poly.exterior.xy
						ax_traj.fill(
							x,
							y,
							color=road_color,
							alpha=0.35,
							label="Drivable Area" if not label_added else None,
							zorder=1,
						)
						label_added = True

	global_route_xy = np.empty((0, 2), dtype=np.float32)
	if global_route is not None:
		route_arr = global_route
		if isinstance(route_arr, torch.Tensor):
			route_arr = route_arr.detach().cpu().numpy()
		else:
			route_arr = np.asarray(route_arr)

		if route_arr.ndim == 3:
			route_arr = route_arr[0]

		if route_arr.ndim == 2 and route_arr.shape[1] >= 2:
			route_xy = route_arr[:, :2]
			valid_mask = np.isfinite(route_xy).all(axis=1)
			global_route_xy = route_xy[valid_mask]

	if global_route_xy.shape[0] >= 2:
		_plot_line_with_arrows(
			ax_traj,
			global_route_xy,
			color="#4E4C4C",
			linewidth=2.8,
			label="Global route",
			linestyle="-.",
			alpha=0.85,
			zorder=2.9,
		)
	elif global_route_xy.shape[0] == 1:
		ax_traj.scatter(
			global_route_xy[0, 0],
			global_route_xy[0, 1],
			color="#4E4C4C",
			s=24,
			label="Global route",
			zorder=2.9,
		)
	for gid in range(group_num):
		color = ego_colors(gid)
		ref_label = "Reference" if gid == 0 else None
		roll_label = "Rollout" if gid == 0 else None
		_plot_line_with_arrows(
			ax_traj,
			ref_traj[gid],
			color=color,
			linewidth=2.0,
			label=ref_label,
			linestyle="--",
			alpha=0.9,
			zorder=3,
		)
		_plot_line_with_arrows(
			ax_traj,
			rollout_xy[gid],
			color=color,
			linewidth=2.0,
			label=roll_label,
			linestyle="-",
			alpha=1.0,
			zorder=4,
		)
		if collision_time_dim is None:
			# No time info; mark the endpoint if collision occurred
			if bool(collision[gid]):
				end_idx = rollout_xy.shape[1] - 1
				ax_traj.scatter(
					rollout_xy[gid, end_idx, 0],
					rollout_xy[gid, end_idx, 1],
					color=color,
					marker="x",
					s=42,
					label="collision" if gid == 0 else None,
				)
		else:
			collision_steps = np.where(collision[gid])[0]
			if collision_steps.size:
				idx = collision_steps[0]
				ax_traj.scatter(
					rollout_xy[gid, idx, 0],
					rollout_xy[gid, idx, 1],
					color=color,
					marker="x",
					s=42,
					label="collision" if gid == 0 else None,
				)

	# Draw ego box at t=0 for context
	if ego_vertices.size > 0:
		for gid in range(group_num):
			ego_color = ego_colors(gid)
			verts = ego_vertices[gid, 0]  # (4, 2) box at t=0
			patch = MplPolygon(
				verts,
				closed=True,
				facecolor=ego_color,
				edgecolor=ego_color,
				alpha=0.05,
				linewidth=2.0,
				label="Ego box (t=0)" if gid == 0 else None,
				zorder=2.5,
			)
			ax_traj.add_patch(patch)

	# Draw ego box at t=9 (10th frame) for context if available
	if ego_vertices.size > 0 and ego_vertices.shape[1] > 9:
		for gid in range(group_num):
			ego_color = ego_colors(gid)
			verts = ego_vertices[gid, collision_horizon]
			patch = MplPolygon(
				verts,
				closed=True,
				facecolor=ego_color,
				edgecolor=ego_color,
				alpha=0.08,
				linewidth=1.6,
				label="Ego box (t=9)" if gid == 0 else None,
				zorder=2.6,
			)
			ax_traj.add_patch(patch)

	# Draw other-agent boxes at t=0 and short rollout centers for context
	if others_vertices.size > 0:
		for gid in range(group_num):
			for agent_idx in range(others_vertices.shape[1]):
				verts = others_vertices[gid, agent_idx, 0]  # (4, 2) box at t=0
				patch = MplPolygon(
					verts,
					closed=True,
					facecolor=others_color,
					edgecolor=others_color,
					alpha=0.05,
					linewidth=1.6,
					label="Other agent box (t=0)" if gid == 0 and agent_idx == 0 else None,
					zorder=1.8,
				)
				ax_traj.add_patch(patch)
	
	# Draw other-agent boxes at t=9 when available
	if others_vertices.size > 0 and others_vertices.shape[2] > 9:
		for gid in range(group_num):
			for agent_idx in range(others_vertices.shape[1]):
				verts = others_vertices[gid, agent_idx, collision_horizon]
				patch = MplPolygon(
					verts,
					closed=True,
					facecolor=others_color,
					edgecolor=others_color,
					alpha=0.01,
					linewidth=1.2,
					label="Other agent box (t=9)" if gid == 0 and agent_idx == 0 else None,
					zorder=1.85,
				)
				ax_traj.add_patch(patch)

	if others_rollout.size > 0:
		for gid in range(group_num):
			color = others_color
			for agent_idx in range(others_rollout.shape[1]):
				traj_xy = others_rollout[gid, agent_idx, :collision_horizon, :2]
				_plot_line_with_arrows(
					ax_traj,
					traj_xy,
					color=color,
					linewidth=2.2,
					label="Other agents" if gid == 0 and agent_idx == 0 else None,
					linestyle="-",
					alpha=0.55,
					zorder=2,
				)

	ax_traj.set_title("Reference vs. rollout trajectories")
	ax_traj.set_xlabel("X (m)")
	ax_traj.set_ylabel("Y (m)")
	ax_traj.grid(True, linestyle=":", alpha=0.35)

	start_xy = ref_traj[:, 0, :2]
	cx = float(start_xy[..., 0].mean())
	cy = float(start_xy[..., 1].mean())
	span = 50.0  # wider window for context
	ax_traj.set_xlim(cx - span / 2, cx + span / 2)
	ax_traj.set_ylim(cy - span / 2, cy + span / 2)
	ax_traj.set_aspect("equal", adjustable="box")
	ax_traj.legend(loc="best", fontsize=8)

	ax_bar.bar(np.arange(group_num), returns, color=[ego_colors(i) for i in range(group_num)])
	ax_bar.set_title("Rollout return")
	ax_bar.set_xlabel("Group")
	ax_bar.set_ylabel("Discounted return")
	ax_bar.grid(True, axis="y", linestyle=":", alpha=0.4)

	_heatmap(ax_coll, collision_plot.astype(float), "Collision", "Greys", vmin=0.0, vmax=max(1.0, collision_plot.max()))
	_heatmap(
		ax_off_global,
		_as_heatmap(off_global_route.astype(float)),
		"Off global route",
		"Purples",
		vmin=0.0,
		vmax=max(1.0, off_global_route.max())
	)
	_heatmap(ax_off_road, _as_heatmap(off_road.astype(float)), "Off road", "BuGn", vmin=0.0, vmax=max(1.0, off_road.max()))
	_heatmap(ax_delta, _as_heatmap(delta_progress), "Delta progress", "coolwarm")
	_heatmap(ax_global, _as_heatmap(global_dev_ratio), "Global deviation", "PuBuGn")
	_heatmap(ax_center, _as_heatmap(center_dev_ratio), "Center deviation", "YlGnBu")
	_heatmap(ax_heading, _as_heatmap(heading_dev_ratio), "Heading deviation", "Blues")
	_heatmap(
		ax_opposite,
		_as_heatmap(opposite_lane.astype(float)),
		"Opposite lane",
		"Oranges",
		vmin=0.0,
		vmax=max(1.0, opposite_lane.max())
	)
	_heatmap(
		ax_emergency,
		_as_heatmap(emergency_lane.astype(float)),
		"Emergency lane",
		"PuRd",
		vmin=0.0,
		vmax=max(1.0, emergency_lane.max())
	)
	_heatmap(ax_red, _as_heatmap(red_light_dev.astype(float)), "Red-light dev", "Reds", vmin=0.0, vmax=max(1.0, red_light_dev.max()))
	_heatmap(ax_stop, _as_heatmap(stop_sign_dev.astype(float)), "Stop-sign dev", "OrRd", vmin=0.0, vmax=max(1.0, stop_sign_dev.max()))

	fig.suptitle(f"{tracker_name} — scenario #{scenario_index}")
	fig.tight_layout()
	out_path = output_dir / f"forward_sim_summary_{scenario_index}_{snapshot_index}.png"
	fig.savefig(out_path, dpi=300)
	plt.close(fig)
	print(f"[INFO] Saved visualization to {out_path.resolve()}")


def run_test(args: argparse.Namespace) -> None:
	if args.benchmark_max_bg_per_chunk:
		benchmark_max_bg_per_chunk(args)
		return

	snapshot_path = _resolve_snapshot_path(args.snapshot, args.snapshot_index)
	frozen = FrozenEgoRolloutBuffer.from_disk(snapshot_path.as_posix())
	ego_config = _load_ego_config(
		Path(args.ego_config),
		route_name=args.route_name,
		ego_fine_tuner=args.ego_fine_tuner,
		cbv_policy=args.cbv_policy_name,
		seed=args.seed,
		buffer_capacity=frozen.buffer_capacity,
	)
	buffer = _restore_buffer(frozen, ego_config)

	data_cfg = OmegaConf.load(args.datamodule_config)
	if "fwd_sim" not in data_cfg:
		raise KeyError("datamodule config must define fwd_sim block")
	traj_eval = TrajEvaluator(data_cfg.fwd_sim)
	device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

	payload = _evaluate_buffer(
		buffer,
		traj_eval,
		device=device,
		scenario_index=args.scenario_index,
	)

	traj_mask = payload["traj_mask"].any(dim=-1)
	rollout_xy = payload["rollout"]["center"][traj_mask].numpy()
	ref_traj = payload["rollout"]["ref_traj"][traj_mask].numpy()
	ego_vertices = payload["rollout"]["ego_vertices"][traj_mask].numpy()  # [G, T, 4, 2]
	others_rollout = payload["rollout"]["others_rollout"][traj_mask].numpy()  # [G, N, T, 5]
	others_vertices = payload["rollout"]["others_vertices"][traj_mask].numpy()  # [G, N, T, 4, 2]

	delta_progress = payload["delta_progress"][traj_mask].numpy()
	global_dev_ratio = payload["global_dev_ratio"][traj_mask].numpy()
	center_dev_ratio = payload["center_dev_ratio"][traj_mask].numpy()
	heading_dev_ratio = payload["heading_dev_ratio"][traj_mask].numpy()
	opposite_lane = payload["opposite_lane"][traj_mask].numpy()
	collision = payload["collision"][traj_mask].numpy()
	emergency_lane = payload["emergency_lane"][traj_mask].numpy()
	off_road = payload["off_road"][traj_mask].numpy()
	off_global_route = payload["off_global_route"][traj_mask].numpy()
	returns = payload["returns"][traj_mask].numpy()
	red_light_dev = payload["red_light_dev"][traj_mask].numpy()
	stop_sign_dev = payload["stop_sign_dev"][traj_mask].numpy()
	global_route = payload["adv_info"].get("global_route")

	_plot_summary(
		ref_traj=ref_traj,
		rollout_xy=rollout_xy,
		ego_vertices=ego_vertices,
		others_rollout=others_rollout,
		others_vertices=others_vertices,
		global_route=global_route,
		delta_progress=delta_progress,
		global_dev_ratio=global_dev_ratio,
		center_dev_ratio=center_dev_ratio,
		heading_dev_ratio=heading_dev_ratio,
		opposite_lane=opposite_lane,
		collision=collision,
		off_road=off_road,
		emergency_lane=emergency_lane,
		off_global_route=off_global_route,
		returns=returns,
		red_light_dev=red_light_dev,
		stop_sign_dev=stop_sign_dev,
		map_polys=payload["adv_info"]["map_polygons"],
		output_dir=Path(args.output_dir),
		tracker_name=data_cfg.fwd_sim.name,
		scenario_index=args.scenario_index,
		snapshot_index=args.snapshot_index,
		sample_count=args.plot_sample_count,
		collision_horizon=args.collision_horizon,
	)


def _build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Forward simulation visualization test")
	parser.add_argument(
		"--snapshot",
		type=str,
		default="data/rollout_data/test",
		help="Path to rollout snapshot (.pkl or directory containing snapshots)",
	)
	parser.add_argument(
		"--snapshot-index",
		type=int,
		default=0,
		help="When --snapshot is a directory, pick the Nth snapshot in sorted order",
	)
	parser.add_argument(
		"--ego-config",
		type=str,
		default="rift/ego/config/sparsedrive.yaml",
		help="Path to ego policy config used when the snapshot was collected",
	)
	parser.add_argument(
		"--datamodule-config",
		type=str,
		default="rift/ego/fine_tuner/config/datamodule/rift_datamodule.yaml",
		help="Datamodule config that hosts the fwd_sim block",
	)
	parser.add_argument("--ego-fine-tuner", type=str, default="grpo", help="Fine-tuner tag stored in the snapshot path")
	parser.add_argument("--cbv-policy-name", type=str, default="cbv_default", help="CBV policy name used during rollout")
	parser.add_argument("--route-name", type=str, default="bench2drive10", help="route name")
	parser.add_argument("--seed", type=int, default=0, help="Seed stored inside the buffer metadata")
	parser.add_argument("--scenario-index", type=int, default=0, help="Which sample inside the snapshot to visualize")
	parser.add_argument("--collision-horizon", type=int, default=15, help="Horizon for collision marking")
	parser.add_argument(
		"--plot-sample-count",
		type=int,
		default=10,
		help="Max group trajectories to plot; if G exceeds this, evenly sample to this count",
	)
	parser.add_argument(
		"--output-dir",
		type=str,
		default="rift/ego/forward_simulation/test/images",
		help="Folder to store generated figures",
	)
	parser.add_argument(
		"--device",
		type=str,
		default="auto",
		help="Torch device (cpu/cuda). Use auto to pick cuda when available",
	)
	parser.add_argument(
		"--max-bg-per-chunk",
		type=int,
		default=32768,
		help="Optional cap on B*G per chunk; when set, chunk size becomes floor(max_bg_per_chunk / G)",
	)
	parser.add_argument(
		"--benchmark-max-bg-per-chunk",
		type=str,
		default="",
		help="Comma-separated max_bg_per_chunk values; when set, run benchmark instead of visualization",
	)
	parser.add_argument(
		"--benchmark-limit",
		type=int,
		default=None,
		help="Optional cap on number of samples to benchmark",
	)
	return parser


if __name__ == "__main__":
	run_test(_build_parser().parse_args())
