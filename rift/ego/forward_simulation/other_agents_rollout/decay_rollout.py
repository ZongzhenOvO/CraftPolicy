#!/usr/bin/env python
# -*- encoding: utf-8 -*-

from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import List
import math
import os

import shapely
import torch
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from nuplan_plugin.maps.maps_datatypes import SemanticMapLayer
from rift.ego.forward_simulation.track_propagate.batch_kinematic_bicycle_model import BatchKinematicBicycleModel
from rift.ego.forward_simulation.traj_eval.route_geometry_check import longitudinal_division_points
from rift.ego.forward_simulation.utils.adv_utils import OTHERS_IDX
from rift.ego.forward_simulation.utils.kinematics_utils import compute_agents_vertices_torch
from rift.ego.forward_simulation.utils.shape_utils import asymmetric_vertices_by_speed


class DecayPropagateRollout:
    name = "DecayPropagateRollout"

    def __init__(
        self,
        rollout_length: int,
        infer_interval: int,
        virtual_time_step: float,
        constant_frames: int = 6,
        majority_k: int = 2,
        connector_brake_zone_ratio: float = 0.1,
        off_connector_brake_zone_ratio: float = 0.4,
        decision_speed_ref: float = 6.0,
        decision_speed_per_frame: float = 1.0,
        decision_frame_max_shift: int = 2,
    ):
        self.rollout_length = rollout_length
        self.T_ratio = infer_interval
        self.virtual_time_step = virtual_time_step
        self.constant_frames = constant_frames
        self.majority_k = majority_k
        self.connector_brake_zone_ratio = connector_brake_zone_ratio
        self.off_connector_brake_zone_ratio = off_connector_brake_zone_ratio
        self.decision_speed_ref = decision_speed_ref
        self.decision_speed_per_frame = decision_speed_per_frame
        self.decision_frame_max_shift = decision_frame_max_shift

        self.step_index = 0
        self.others_pred_rollout = None
        self.others_pred_vertices = None
        self.batch_kinematic_bicycle_model = BatchKinematicBicycleModel(self.virtual_time_step)

    def to(self, device):
        self.batch_kinematic_bicycle_model.to(device)
        return self

    def _get_off_lane_connector_matrix_traj(
        self,
        connector_unions,
        traj_vertices: torch.Tensor,  # [B, N, T, 4, 2]
    ) -> torch.BoolTensor:
        B, N, T, _, _ = traj_vertices.shape
        device = traj_vertices.device
        off_lane_connector_matrix = torch.ones((B, N, T), dtype=torch.bool, device=device)
        division_points_np = longitudinal_division_points(traj_vertices).cpu().view(B, -1, 2).numpy()

        def _process_one(b_idx: int):
            connector_union = connector_unions[b_idx]
            if connector_union is None:
                return None
            pts = division_points_np[b_idx]
            inside = shapely.contains_xy(connector_union, pts[:, 0], pts[:, 1])
            off = (~inside).reshape(N, T, 3)
            return torch.from_numpy(off.sum(axis=-1) >= self.majority_k)

        if B == 1:
            results = [_process_one(0)]
        else:
            max_workers = min(os.cpu_count() or 1, 32)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                results = list(pool.map(_process_one, range(B)))

        for b_idx, mask in enumerate(results):
            if mask is not None:
                off_lane_connector_matrix[b_idx].copy_(mask.to(device, non_blocking=True))

        return off_lane_connector_matrix

    def _build_connector_unions(self, batch_map_polys):
        B = len(batch_map_polys)
        connector_unions = [None] * B
        cache = {}
        cache_lock = Lock()
        cache_miss = object()

        def _process_one(b_idx: int):
            token_ids = tuple(sorted(batch_map_polys[b_idx].keys()))
            cached = cache.get(token_ids, cache_miss)
            if cached is not cache_miss:
                return b_idx, cached

            lane_connector_polys = []
            for obj in batch_map_polys[b_idx].values():
                if obj.get("type") != SemanticMapLayer.LANE_CONNECTOR:
                    continue
                poly = obj.get("polygon")
                if isinstance(poly, Polygon):
                    lane_connector_polys.append(poly)
                elif isinstance(poly, MultiPolygon):
                    lane_connector_polys.extend(list(poly.geoms))
            union = unary_union(lane_connector_polys) if lane_connector_polys else None

            with cache_lock:
                existing = cache.get(token_ids, cache_miss)
                if existing is cache_miss:
                    cache[token_ids] = union
                else:
                    union = existing

            return b_idx, union

        if B == 1:
            b_idx, union = _process_one(0)
            connector_unions[b_idx] = union
        else:
            max_workers = min(os.cpu_count() or 1, 32)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for b_idx, union in pool.map(_process_one, range(B)):
                    connector_unions[b_idx] = union

        return connector_unions

    def _classify_on_connector_once(self, batch_data, center_bn2: torch.Tensor, heading_bn: torch.Tensor, shape_bn2: torch.Tensor):
        connector_unions = self._build_connector_unions(batch_data["map_polys"])
        if not any(union is not None for union in connector_unions):
            B, N, _ = center_bn2.shape
            return torch.zeros((B, N), dtype=torch.bool, device=center_bn2.device)

        vertices = compute_agents_vertices_torch(
            center=center_bn2.unsqueeze(2),   # [B, N, 1, 2]
            heading=heading_bn.unsqueeze(2),  # [B, N, 1]
            shape=shape_bn2,                  # [B, N, 2]
        )  # [B, N, 1, 4, 2]
        off = self._get_off_lane_connector_matrix_traj(connector_unions, vertices)  # [B, N, 1]
        return ~off[..., 0]

    def _classify_on_connector_history(
        self,
        batch_data,
        center_bnt2: torch.Tensor,
        heading_bnt: torch.Tensor,
        shape_bn2: torch.Tensor,
        decision_frame_bn: torch.Tensor,
    ):
        connector_unions = self._build_connector_unions(batch_data["map_polys"])
        if center_bnt2.shape[2] == 0 or (not any(union is not None for union in connector_unions)):
            B, N, _, _ = center_bnt2.shape
            return torch.zeros((B, N), dtype=torch.bool, device=center_bnt2.device)

        vertices = compute_agents_vertices_torch(
            center=center_bnt2,   # [B, N, T, 2]
            heading=heading_bnt,  # [B, N, T]
            shape=shape_bn2,      # [B, N, 2]
        )  # [B, N, T, 4, 2]
        off = self._get_off_lane_connector_matrix_traj(connector_unions, vertices)  # [B, N, T]
        T = center_bnt2.shape[2]
        history_idx = torch.arange(T, device=center_bnt2.device).view(1, 1, T)
        valid_history_mask = history_idx < decision_frame_bn.unsqueeze(-1)
        return ((~off) & valid_history_mask).any(dim=-1)

    def _compute_speed_adaptive_decision_frame(self, init_speed_bn: torch.Tensor) -> torch.Tensor:
        max_frame = max(self.rollout_length - 1, 0)
        base_decision_frame = min(self.constant_frames, max_frame)

        if self.decision_speed_per_frame <= 0:
            return torch.full_like(init_speed_bn, fill_value=base_decision_frame, dtype=torch.long)

        shift = torch.round((self.decision_speed_ref - init_speed_bn) / self.decision_speed_per_frame).to(torch.long)
        shift = shift.clamp(-self.decision_frame_max_shift, self.decision_frame_max_shift)
        decision_frame_bn = (base_decision_frame + shift).clamp(0, max_frame)
        return decision_frame_bn

    def batch_others_rollout(self, batch_data, batch_mask) -> List[torch.Tensor]:
        states = batch_data["others_states"]
        actions = batch_data["others_act"]
        others_shape = states[:, :, OTHERS_IDX["width"]:OTHERS_IDX["length"] + 1]

        B, N, _ = states.shape
        _, G, _, _ = batch_data["traj"].shape
        device, dtype = states.device, states.dtype

        cur_loc = states[..., OTHERS_IDX["x"]:OTHERS_IDX["y"] + 1]
        cur_hdg = states[..., OTHERS_IDX["h"]]
        cur_spd = states[..., OTHERS_IDX["speed"]]

        batch_others_rollout = torch.empty((B, N, self.rollout_length, 5), device=device, dtype=dtype)
        batch_others_rollout[..., 0, 0:2] = cur_loc
        batch_others_rollout[..., 0, 2] = cur_hdg
        batch_others_rollout[..., 0, 3] = cur_spd * torch.cos(cur_hdg)
        batch_others_rollout[..., 0, 4] = cur_spd * torch.sin(cur_hdg)

        loc = cur_loc.reshape(-1, 2)
        hdg = cur_hdg.reshape(-1)
        spd = cur_spd.reshape(-1)
        act = actions.reshape(-1, 3)

        def _write_step(t: int):
            loc_b = loc.view(B, N, 2)
            hdg_b = hdg.view(B, N)
            spd_b = spd.view(B, N)
            batch_others_rollout[..., t, 0:2] = loc_b
            batch_others_rollout[..., t, 2] = hdg_b
            batch_others_rollout[..., t, 3] = spd_b * torch.cos(hdg_b)
            batch_others_rollout[..., t, 4] = spd_b * torch.sin(hdg_b)

        decision_frame_bn = self._compute_speed_adaptive_decision_frame(cur_spd)
        decision_frame_flat = decision_frame_bn.reshape(-1)
        max_decision_frame = int(decision_frame_flat.max().item()) if decision_frame_flat.numel() > 0 else 0

        if max_decision_frame > 0:
            loc_hist = cur_loc.reshape(-1, 2).clone()
            hdg_hist = cur_hdg.reshape(-1).clone()
            spd_hist = cur_spd.reshape(-1).clone()

            history_center = torch.empty((B, N, max_decision_frame, 2), device=device, dtype=dtype)
            history_heading = torch.empty((B, N, max_decision_frame), device=device, dtype=dtype)
            history_center[..., 0, :] = loc_hist.view(B, N, 2)
            history_heading[..., 0] = hdg_hist.view(B, N)

            for t_hist in range(1, max_decision_frame):
                loc_hist, hdg_hist, spd_hist = self.batch_kinematic_bicycle_model.forecast_other_vehicles(
                    loc_hist, hdg_hist, spd_hist, act
                )
                history_center[..., t_hist, :] = loc_hist.view(B, N, 2)
                history_heading[..., t_hist] = hdg_hist.view(B, N)

            on_connector_bn = self._classify_on_connector_history(
                batch_data=batch_data,
                center_bnt2=history_center,
                heading_bnt=history_heading,
                shape_bn2=others_shape,
                decision_frame_bn=decision_frame_bn,
            )
        else:
            on_connector_bn = torch.zeros((B, N), dtype=torch.bool, device=device)

        on_connector_flat = on_connector_bn.reshape(-1)
        base_brake = torch.clamp(act[:, 2], 0.0, 1.0)

        for t in range(1, self.rollout_length):
            act_t = act.clone()
            pre_decision_mask = t <= decision_frame_flat
            post_decision_mask = ~pre_decision_mask

            if post_decision_mask.any():
                act_t[post_decision_mask, 0] = 0.0

                post_step = (t - decision_frame_flat[post_decision_mask]).to(dtype)
                post_total = (self.rollout_length - 1 - decision_frame_flat[post_decision_mask]).to(dtype)

                off_connector_ramp = torch.ceil(post_total * self.off_connector_brake_zone_ratio).clamp(min=1.0)
                connector_ramp = torch.ceil(post_total * self.connector_brake_zone_ratio).clamp(min=1.0)

                off_progress = (post_step / off_connector_ramp).clamp(max=1.0)
                conn_progress = (post_step / connector_ramp).clamp(max=1.0)

                base_brake_post = base_brake[post_decision_mask]
                brake_post = base_brake_post + (1.0 - base_brake_post) * off_progress

                connector_post_mask = on_connector_flat[post_decision_mask]
                brake_post[connector_post_mask] = (
                    base_brake_post[connector_post_mask]
                    + (1.0 - base_brake_post[connector_post_mask]) * conn_progress[connector_post_mask]
                )

                act_t[post_decision_mask, 2] = brake_post

            loc, hdg, spd = self.batch_kinematic_bicycle_model.forecast_other_vehicles(loc, hdg, spd, act_t)
            _write_step(t)

        speed_bt = torch.linalg.norm(batch_others_rollout[..., 3:5], dim=-1)
        verts_bn = asymmetric_vertices_by_speed(
            center=batch_others_rollout[..., :2],
            heading=batch_others_rollout[..., 2],
            speed=speed_bt,
            base_shape=others_shape,
        )

        others_rollout = batch_others_rollout.unsqueeze(1).expand(-1, G, -1, -1, -1)
        others_vertices = verts_bn.unsqueeze(1).expand(-1, G, -1, -1, -1, -1)

        return {
            "others_rollout": others_rollout,
            "others_vertices": others_vertices,
        }
