#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate a synthetic style-preview figure for plot_policy_distribution.py."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str((ROOT / ".tmp" / "mplconfig").resolve()))


def _ensure_parent_module(module_name: str) -> types.ModuleType:
    module = sys.modules.get(module_name)
    if module is None:
        module = types.ModuleType(module_name)
        sys.modules[module_name] = module
    return module


def _install_plot_module_stubs() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    torch_mod = types.ModuleType("torch")

    def _identity_decorator():
        def _wrap(fn):
            return fn

        return _wrap

    torch_mod.inference_mode = _identity_decorator
    torch_mod.nn = types.SimpleNamespace(Module=object)
    torch_mod.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_mod.device = lambda *args, **kwargs: None
    sys.modules.setdefault("torch", torch_mod)

    mmcv_mod = types.ModuleType("mmcv")
    mmcv_mod.Config = type("Config", (), {"fromfile": staticmethod(lambda *_args, **_kwargs: None)})
    sys.modules.setdefault("mmcv", mmcv_mod)

    mmcv_models = types.ModuleType("mmcv.models")
    sys.modules.setdefault("mmcv.models", mmcv_models)
    mmcv_models_builder = types.ModuleType("mmcv.models.builder")
    mmcv_models_builder.build_model = lambda *args, **kwargs: None
    sys.modules.setdefault("mmcv.models.builder", mmcv_models_builder)

    mmcv_parallel = types.ModuleType("mmcv.parallel")
    mmcv_parallel.DataContainer = type("DataContainer", (), {})
    sys.modules.setdefault("mmcv.parallel", mmcv_parallel)

    omega_mod = types.ModuleType("omegaconf")
    omega_mod.OmegaConf = type(
        "OmegaConf",
        (),
        {
            "load": staticmethod(lambda *_args, **_kwargs: {}),
            "to_container": staticmethod(lambda cfg, resolve=True: cfg),
        },
    )
    sys.modules.setdefault("omegaconf", omega_mod)

    class _StubExterior:
        def __init__(self, coords: list[tuple[float, float]]):
            xs = [float(item[0]) for item in coords] + [float(coords[0][0])]
            ys = [float(item[1]) for item in coords] + [float(coords[0][1])]
            self.xy = (np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32))

    class _StubPolygon:
        def __init__(self, coords: list[tuple[float, float]]):
            self._coords = coords
            self.exterior = _StubExterior(coords)
            self.is_valid = True

    class _StubMultiPolygon:
        def __init__(self, geoms: list[_StubPolygon]):
            self.geoms = geoms

    shapely_mod = types.ModuleType("shapely")
    sys.modules.setdefault("shapely", shapely_mod)
    shapely_geometry = types.ModuleType("shapely.geometry")
    shapely_geometry.Polygon = _StubPolygon
    shapely_geometry.MultiPolygon = _StubMultiPolygon
    sys.modules.setdefault("shapely.geometry", shapely_geometry)

    _ensure_parent_module("rift")
    _ensure_parent_module("rift.ego")
    _ensure_parent_module("rift.ego.b2d")
    _ensure_parent_module("rift.ego.b2d.adzoo")
    sparse_mod = _ensure_parent_module("rift.ego.b2d.adzoo.sparsedrive")
    sparse_mod.mmdet3d_plugin = object()

    _ensure_parent_module("rift.ego.b2d.utils")
    cfg_utils_mod = _ensure_parent_module("rift.ego.b2d.utils.config_utils")
    cfg_utils_mod.override_cfg = lambda cfg, override: cfg
    traj_utils_mod = _ensure_parent_module("rift.ego.b2d.utils.traj_utils")
    traj_utils_mod.merge_spatial_and_speed_trajectories = lambda path, speed: path

    _ensure_parent_module("rift.ego.fine_tuner")
    feature_decoder_mod = _ensure_parent_module("rift.ego.fine_tuner.feature_decoder")
    feature_decoder_mod.build_feature_decoder = lambda *args, **kwargs: None
    fine_tuner_utils = _ensure_parent_module("rift.ego.fine_tuner.utils")
    fine_tuner_utils.load_actor_weights_from_checkpoint = lambda *args, **kwargs: None
    fine_tuner_utils.resolve_fine_tuner_spec = lambda *args, **kwargs: None

    _ensure_parent_module("rift.ego.forward_simulation")
    _ensure_parent_module("rift.ego.forward_simulation.utils")
    adv_utils_mod = _ensure_parent_module("rift.ego.forward_simulation.utils.adv_utils")
    adv_utils_mod.rotate_local_traj_by_angle = lambda xy, angle=0.0: xy

    _ensure_parent_module("rift.gym_carla")
    _ensure_parent_module("rift.gym_carla.buffer")
    rollout_mod = _ensure_parent_module("rift.gym_carla.buffer.ego_rollout_buffer")
    rollout_mod.FrozenEgoRolloutBuffer = type("FrozenEgoRolloutBuffer", (), {})


_install_plot_module_stubs()


def _load_plot_module_from_path() -> types.ModuleType:
    module_name = "craftpolicy_plot_policy_distribution"
    module_path = ROOT / "tools" / "plot" / "plot_policy_distribution.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


plot_mod = _load_plot_module_from_path()
Polygon = importlib.import_module("shapely.geometry").Polygon


def _make_lane_polygon(xmin: float, xmax: float, ymin: float, ymax: float) -> Polygon:
    return Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)])


def _build_mock_adv_info() -> dict:
    return {
        "map_polygons": {
            "h_main": {
                "polygon": _make_lane_polygon(-20.0, 34.0, -2.4, 2.4),
                "global_route_lane": True,
                "centerline": np.array([[-20.0, 0.0], [34.0, 0.0]], dtype=np.float32),
            },
            "h_shoulder": {
                "polygon": _make_lane_polygon(-20.0, 34.0, -4.6, 4.6),
                "global_route_lane": False,
                "centerline": np.array([[-20.0, 0.0], [34.0, 0.0]], dtype=np.float32),
            },
            "v_branch": {
                "polygon": _make_lane_polygon(14.6, 19.4, -2.0, 23.0),
                "global_route_lane": False,
                "centerline": np.array([[17.0, -2.0], [17.0, 23.0]], dtype=np.float32),
            },
        },
    }


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _generate_trajectory_library(num_modes: int = 512, num_future_points: int = 4) -> np.ndarray:
    t = np.linspace(0.0, 1.0, num_future_points + 1, dtype=np.float32)
    trajs = []
    for idx in range(num_modes):
        lane_group = idx / max(num_modes - 1, 1)
        lateral_target = np.interp(lane_group, [0.0, 0.25, 0.55, 0.8, 1.0], [-4.2, -1.7, 0.2, 2.7, 5.2])
        curvature_bias = np.interp(lane_group, [0.0, 0.4, 0.7, 1.0], [-0.6, -0.15, 0.15, 0.8])
        velocity = 2.4 + 1.4 * np.sin(0.13 * idx + 0.4) + 0.35 * np.cos(0.05 * idx)
        x = 6.8 + 11.8 * t + 0.8 * velocity * (t**1.5)

        lane_change = _smoothstep((t - 0.18) / 0.72)
        early_bloom = _smoothstep((t - 0.08) / 0.35)
        y = lateral_target * lane_change + curvature_bias * (t**2) + 0.18 * np.sin((idx * 0.07) + 2.6 * t) * early_bloom

        if idx % 11 == 0:
            y += 1.35 * (t**3)
            x -= 0.4 * (t**2)
        if idx % 17 == 0:
            y -= 0.95 * (t**2.4)
        if idx % 29 == 0:
            y += 0.55 * np.sin(4.5 * t) * (t**1.7)

        trajs.append(np.stack([x, y], axis=1))
    return np.asarray(trajs, dtype=np.float32)


def _build_policy_probs(num_modes: int, focus: tuple[float, ...], sharpness: float, floor: float, ripple: float) -> np.ndarray:
    x = np.linspace(0.0, 1.0, num_modes, dtype=np.float32)
    density = np.full(num_modes, floor, dtype=np.float32)
    widths = np.linspace(0.018, 0.07, len(focus), dtype=np.float32)
    weights = np.linspace(1.0, 0.55, len(focus), dtype=np.float32)
    for center, width, weight in zip(focus, widths, weights):
        density += weight * np.exp(-0.5 * ((x - center) / width) ** 2)
    density *= 1.0 + ripple * np.sin(16.0 * np.pi * x + 0.4) + 0.04 * np.cos(41.0 * x)
    density = np.clip(density, 1e-8, None)
    density = density**sharpness
    density /= density.sum()
    return density.astype(np.float32)


def _build_mock_policy_results(trajs: np.ndarray) -> list[plot_mod.PolicyPlotResult]:
    policy_defs = [
        ("pretrained", "Pretrained", (0.30, 0.52, 0.76), 1.15, 0.015, 0.07),
        ("reinforce_plus", "REINFORCE++", (0.25, 0.41, 0.66), 1.20, 0.014, 0.06),
        ("ppo", "PPO", (0.38, 0.57, 0.70), 1.24, 0.013, 0.055),
        ("grpo", "GRPO", (0.47, 0.64, 0.78), 1.28, 0.012, 0.05),
        ("craft", "CRAFT", (0.55, 0.68, 0.82), 1.30, 0.012, 0.05),
    ]
    results: list[plot_mod.PolicyPlotResult] = []
    for key, title, focus, sharpness, floor, ripple in policy_defs:
        probs = _build_policy_probs(len(trajs), focus=focus, sharpness=sharpness, floor=floor, ripple=ripple)
        results.append(plot_mod.PolicyPlotResult(key=key, title=title, probs=probs, trajs=trajs))
    return results


def _build_mock_scene() -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, list[plot_mod.PolicyPlotResult]]:
    adv_info = _build_mock_adv_info()
    ego_state = np.array([7.4, 0.25, 0.02, 0.0, 0.0, 0.0, 2.1, 4.7], dtype=np.float32)
    others_states = np.array(
        [
            [0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 2.0, 4.5],
            [23.0, 6.5, np.pi / 2.0, 0.0, 0.0, 0.0, 2.0, 4.6],
            [26.0, -1.1, 0.02, 0.0, 0.0, 0.0, 2.0, 4.4],
        ],
        dtype=np.float32,
    )
    route_xy = np.array([[2.5, 0.2], [12.5, 0.15], [18.0, -0.2], [22.0, -4.0], [24.0, -11.0], [24.0, -20.0]], dtype=np.float32)

    trajs = _generate_trajectory_library()
    return adv_info, ego_state, others_states, route_xy, _build_mock_policy_results(trajs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a synthetic style preview for policy distribution plotting.")
    parser.add_argument(
        "--output",
        type=str,
        default="assets/policy_distribution/style_preview_mock.png",
        help="Output image path relative to repo root unless absolute.",
    )
    parser.add_argument("--scene-span", type=float, default=50.0)
    parser.add_argument("--render-top-k", type=int, default=22)
    parser.add_argument("--rank-top-k", type=int, default=10)
    args = parser.parse_args()

    adv_info, ego_state, others_states, route_xy, policy_results = _build_mock_scene()
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = (ROOT / output_path).resolve()

    plot_args = types.SimpleNamespace(
        scene_span=args.scene_span,
        render_top_k=args.render_top_k,
        rank_top_k=args.rank_top_k,
    )

    plot_mod._plot_figure(
        output_path=output_path,
        adv_info=adv_info,
        ego_state=ego_state,
        others_states=others_states,
        route_xy=route_xy,
        policy_results=policy_results,
        args=plot_args,
    )
    print(f"[INFO] Saved style preview to {output_path}")


if __name__ == "__main__":
    main()
