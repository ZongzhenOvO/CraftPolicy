#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Render one snapshot scene with current and pretrained policy distributions."""

from __future__ import annotations

import argparse
import importlib

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

try:
    import seaborn as sns
except ModuleNotFoundError:  # pragma: no cover - optional style dependency
    sns = None
import torch
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import FancyBboxPatch
from matplotlib.patches import PathPatch
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MplPath
from mmcv import Config
from mmcv.models.builder import build_model
from mmcv.parallel import DataContainer
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from omegaconf import OmegaConf
from shapely.geometry import MultiPolygon, Polygon

from rift.ego.b2d.utils.config_utils import override_cfg
from rift.ego.b2d.utils.traj_utils import merge_spatial_and_speed_trajectories
from rift.ego.fine_tuner.feature_decoder import build_feature_decoder
from rift.ego.fine_tuner.utils import (
    load_actor_weights_from_checkpoint,
    resolve_fine_tuner_spec,
)
from rift.ego.forward_simulation.utils.adv_utils import rotate_local_traj_by_angle
from rift.gym_carla.buffer.ego_rollout_buffer import FrozenEgoRolloutBuffer


ROOT = Path(__file__).resolve().parents[2]

warnings.filterwarnings(
    "ignore",
    message=r"DeprecationWarning: pretrained is deprecated, please use \"init_cfg\" instead",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"The arguments `dropout` in MultiheadAttention has been deprecated.*",
    category=UserWarning,
)
warnings.filterwarnings("ignore", category=matplotlib.MatplotlibDeprecationWarning)


class _Logger:
    def log(self, message: str, color: str = "white") -> None:
        del color
        print(message)


@dataclass(frozen=True)
class PolicyEvalSpec:
    key: str
    title: str
    source: str
    checkpoint_input: str | None
    fine_tuner_name: str | None
    override_params: dict[str, Any]


@dataclass(frozen=True)
class PolicyPlotResult:
    key: str
    title: str
    probs: np.ndarray
    trajs: np.ndarray


_POLICY_NAME_ALIASES = {
    "pretrained": "pretrained",
    "craft": "craft",
    "ppo": "ppo",
    "grpo": "grpo",
    "reinforce_plus": "reinforce_plus",
    "reinforce-plus": "reinforce_plus",
    "reinforce++": "reinforce_plus",
    "reinforcepp": "reinforce_plus",
}

_POLICY_DISPLAY_NAMES = {
    "pretrained": "Pre-trained",
    "reinforce_plus": "REINFORCE++",
    "ppo": "PPO",
    "grpo": "GRPO",
    "craft": "CRAFT",
}

_POLICY_CMAP_COLORS = ["#D1C2E4", "#7E4FA5"]
_POLICY_CMAP = (
    sns.blend_palette(_POLICY_CMAP_COLORS, as_cmap=True)
    if sns is not None
    else mcolors.LinearSegmentedColormap.from_list("policy_prob", _POLICY_CMAP_COLORS)
)
_TOP_ONE_COLOR = "#815BA0"

# Per-panel distribution-axis/annotation config.
# Values are fractions in [0, 1] over each panel's full mode-index span.
# You can tune every panel independently.
_PANEL_DISTRIBUTION_CONFIG: dict[str, dict[str, tuple[float, float] | None]] = {
    "default": {
        "xlim_ratio": (0.0, 1.0),
        "original_ratio": (0.005, 0.18),
        "fine_tuned_ratio": (0.4, 0.5),
    },
    # Pretrained panel: no fine_tuned_ratio by default.
    "pretrained": {
        "xlim_ratio": (0.0, 1.0),
        "original_ratio": (0.005, 0.18),
        "fine_tuned_ratio": None,
    },
    "reinforce_plus": {
        "xlim_ratio": (0.0, 1.0),
        "original_ratio": (0.005, 0.18),
        "fine_tuned_ratio": None,
    },
    "ppo": {
        "xlim_ratio": (0.0, 1.0),
        "original_ratio": (0.005, 0.18),
        "fine_tuned_ratio": None,
    },
    "grpo": {
        "xlim_ratio": (0.0, 1.0),
        "original_ratio": (0.005, 0.18),
        "fine_tuned_ratio": (0.26, 0.40),
    },
    "craft": {
        "xlim_ratio": (0.0, 1.0),
        "original_ratio": (0.005, 0.18),
        "fine_tuned_ratio": (0.26, 0.40),
    },
}

_EGO_ALGORITHM_ALIASES = {
    "sparsedrive_scorer": "sparsedrive_scorer",
    "sparsedrive": "sparsedrive_scorer",
    "hip_ad": "hip_ad",
    "hipad": "hip_ad",
}

_EGO_ALGORITHM_BOOTSTRAP_MODULES = {
    "sparsedrive_scorer": (
        "rift.ego.b2d.adzoo.sparsedrive.mmdet3d_plugin",
        "adzoo.sparsedrive.mmdet3d_plugin",
    ),
    "hip_ad": (
        "rift.ego.b2d.adzoo.hip_ad.mmdet3d_plugin",
        "adzoo.hip_ad.mmdet3d_plugin",
    ),
}

_EGO_ALGORITHM_DEFAULT_CONFIGS = {
    "sparsedrive_scorer": "rift/ego/config/sparsedrive_scorer.yaml",
    "hip_ad": "rift/ego/config/hip_ad.yaml",
}


def _repo_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    return path if path.is_absolute() else (ROOT / path).resolve()


def _resolve_snapshot(path_like: str) -> Path:
    path = Path(path_like)
    if path.is_dir():
        files = sorted(path.glob("*.pkl")) or sorted(path.glob("*.pkl.used"))
        if not files:
            raise FileNotFoundError(f"No snapshot found under {path}")
        if len(files) > 1:
            raise ValueError(f"Multiple snapshots found under {path}; please pass an explicit .pkl path via --snapshot")
        path = files[0]
    while path.suffix == ".used":
        path = path.with_suffix("")
    if path.suffix != ".pkl" or not path.exists():
        raise FileNotFoundError(f"Invalid snapshot path: {path}")
    return path


def _resolve_ego_config_path(args: argparse.Namespace) -> Path:
    if args.ego_config:
        return _repo_path(args.ego_config)
    algorithm_key = _normalize_ego_algorithm(args.ego_algorithm)
    default_cfg = _EGO_ALGORITHM_DEFAULT_CONFIGS.get(algorithm_key)
    if default_cfg is None:
        raise ValueError(f"No default config mapping found for ego algorithm {algorithm_key!r}")
    return _repo_path(default_cfg)


def _load_ego_config(args: argparse.Namespace, buffer_capacity: int, ego_config_path: Path) -> dict[str, Any]:
    cfg = OmegaConf.to_container(OmegaConf.load(ego_config_path), resolve=True)
    cfg["ego_fine_tuner"] = args.ego_fine_tuner
    cfg["cbv_policy_name"] = args.cbv_policy_name
    cfg["route_name"] = args.route_name
    cfg["repetitions"] = args.repetitions
    cfg["seed"] = args.seed
    cfg["buffer_capacity"] = buffer_capacity
    cfg["ROOT_DIR"] = cfg.get("ROOT_DIR") or ROOT.as_posix()
    return cfg


def _resolve_model_name(ego_config: dict[str, Any]) -> str:
    model_name = ego_config.get("name") or ego_config.get("policy_name")
    if not model_name:
        raise KeyError("ego_config must contain either 'name' or 'policy_name'")
    return str(model_name)


def _build_ft_run_dir(args: argparse.Namespace, ego_config: dict[str, Any], fine_tuner_name: str) -> Path:
    model_name = _resolve_model_name(ego_config)
    model_path = ego_config.get("model_path")
    if model_path:
        base_dir = _repo_path(model_path)
    else:
        base_dir = _repo_path(Path("rift/ego/model_ckpt") / model_name)
    return base_dir / f"{args.route_name}x{args.repetitions}-{fine_tuner_name}_finetuner-{args.cbv_policy_name}-seed{args.seed}"


def _pick_latest_iteration_checkpoint(run_dir: Path) -> Path:
    if not run_dir.exists() or not run_dir.is_dir():
        raise FileNotFoundError(f"Fine-tuned run directory does not exist: {run_dir}")

    ckpts = sorted(run_dir.glob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No .ckpt files found under {run_dir}")

    ranked: list[tuple[int, int, float, Path]] = []
    for ckpt in ckpts:
        name = ckpt.name
        iter_match = re.search(r"iteration=(\d+)", name)
        epoch_match = re.search(r"epoch=(-?\d+)", name)
        if iter_match is None:
            continue
        iteration = int(iter_match.group(1))
        epoch = int(epoch_match.group(1)) if epoch_match else -1
        ranked.append((iteration, epoch, ckpt.stat().st_mtime, ckpt))

    if ranked:
        ranked.sort(key=lambda item: (item[0], item[1], item[2]))
        return ranked[-1][3]

    # Fallback when filenames do not contain iteration=... pattern.
    ckpts.sort(key=lambda p: p.stat().st_mtime)
    return ckpts[-1]


def _build_actor(ego_config: dict[str, Any], override_params: dict[str, Any]) -> torch.nn.Module:
    cfg = Config.fromfile(_repo_path(ego_config["config_path"]).as_posix())
    if override_params:
        cfg = override_cfg(cfg, override_params)
    if getattr(cfg, "plugin", False):
        importlib.import_module(".".join((Path(cfg.base_dir) / cfg.plugin_dir).parts))
    return build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))


def _decode_feature(obs: dict[str, Any], decoder, device: torch.device) -> dict[str, Any]:
    batch = decoder.collate_decoded_features(decoder.decode_many([obs["feature"]], max_workers=1), samples_per_gpu=1)
    output = {}
    for key, value in batch.items():
        if isinstance(value, DataContainer):
            value = value.data[0]
        elif isinstance(value, (list, tuple)) and value and isinstance(value[0], DataContainer):
            value = value[0].data
        if isinstance(value, torch.Tensor):
            value = value.to(device)
        output[key] = value
    return output


@torch.inference_mode()
def _forward(actor: torch.nn.Module, feature_batch: dict[str, Any]) -> dict[str, Any]:
    result = actor(**feature_batch)
    result = result[0] if isinstance(result, (list, tuple)) else result
    if not isinstance(result, dict) or "planning_logits" not in result:
        raise RuntimeError("Actor output does not contain planning_logits")
    return result


def _local_to_global(
    local_trajs: torch.Tensor,
    ego_state: torch.Tensor,
    source: str,
) -> np.ndarray:
    """Convert local trajectories to global coordinates.

    - snapshot: use trajectories as-is.
    - checkpoint/model output: use trajectories after algorithm-specific
      preparation in _extract_policy.
    """
    local_trajs = torch.as_tensor(local_trajs, dtype=torch.float32)
    if local_trajs.ndim == 4 and local_trajs.shape[0] == 1:
        local_trajs = local_trajs[0]
    local_xy = local_trajs[..., :2]

    if source not in {"snapshot", "checkpoint"}:
        raise ValueError(f"Unsupported source={source}; expected one of snapshot/checkpoint")

    zero = torch.zeros((local_xy.shape[0], 1, 2), dtype=local_xy.dtype, device=local_xy.device)
    local_xy = torch.cat([zero, local_xy], dim=1)

    ego_state = torch.as_tensor(ego_state, dtype=torch.float32, device=local_xy.device)
    heading = ego_state[2]
    cos_h = torch.cos(heading)
    sin_h = torch.sin(heading)
    rot_local_to_global = torch.stack(
        (
            torch.stack([cos_h, sin_h], dim=-1),
            torch.stack([-sin_h, cos_h], dim=-1),
        ),
        dim=-2,
    )
    global_xy = torch.matmul(local_xy, rot_local_to_global) + ego_state[:2]
    return global_xy.cpu().numpy()


def _extract_scene(obs: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None]:
    adv = obs["adv_info"]
    ego_state = torch.as_tensor(adv["ego_state"]).cpu().numpy()
    others_states = torch.as_tensor(adv["others_states"]).cpu().numpy()
    route = adv.get("global_route")
    route_xy = None
    if route is not None:
        route_xy = torch.as_tensor(route).cpu().numpy()
        if route_xy.ndim == 3:
            route_xy = route_xy[0]
        if route_xy.ndim == 2 and route_xy.shape[1] >= 2:
            route_xy = route_xy[:, :2]
            route_xy = route_xy[np.isfinite(route_xy).all(axis=1)]
        else:
            route_xy = None
    return adv, ego_state, others_states, route_xy


def _extract_policy(
    actor_output: dict[str, Any] | None,
    adv_info: dict[str, Any],
    temperature: float,
    source: str,
    ego_algorithm: str,
) -> tuple[np.ndarray, np.ndarray]:
    if source == "snapshot":
        if "logits" not in adv_info or "trajectories" not in adv_info:
            raise KeyError("Snapshot adv_info must contain both 'logits' and 'trajectories'")
        logits = torch.as_tensor(adv_info["logits"], dtype=torch.float32)
        local_trajs = torch.as_tensor(adv_info["trajectories"], dtype=torch.float32)
    else:
        if actor_output is None:
            raise ValueError("actor_output is required when source='checkpoint'")
        logits = torch.as_tensor(actor_output["planning_logits"], dtype=torch.float32).reshape(-1)
        algorithm_key = _normalize_ego_algorithm(ego_algorithm)
        local_trajs = None

        if algorithm_key == "hip_ad":
            path_trajs = actor_output.get("path_trajectories")
            speed_trajs = actor_output.get("speed_trajectories")
            if path_trajs is not None and speed_trajs is not None:
                path_trajs = rotate_local_traj_by_angle(torch.as_tensor(path_trajs, dtype=torch.float32), angle=-torch.pi / 2)
                speed_trajs = torch.as_tensor(speed_trajs, dtype=torch.float32)
                local_trajs = merge_spatial_and_speed_trajectories(path_trajs, speed_trajs)

        elif algorithm_key == "sparsedrive_scorer":
            planning_trajs = actor_output.get("planning_trajectories")
            if planning_trajs is not None:
                local_trajs = rotate_local_traj_by_angle(torch.as_tensor(planning_trajs, dtype=torch.float32), angle=-torch.pi / 2)

        if local_trajs is None:
            local_trajs = torch.as_tensor(adv_info["trajectories"], dtype=torch.float32)

    probs = torch.softmax(logits / max(temperature, 1e-6), dim=-1).cpu().numpy()
    global_trajs = _local_to_global(
        local_trajs,
        adv_info["ego_state"],
        source=source,
    )
    if len(probs) != len(global_trajs):
        raise ValueError(f"Probability count {len(probs)} does not match trajectory count {len(global_trajs)} for source={source}")
    return probs, global_trajs


def _normalize_policy_name(name: str) -> str:
    key = str(name).strip().lower()
    if not key:
        raise ValueError("Policy name cannot be empty")
    return _POLICY_NAME_ALIASES.get(key, key)


def _default_policy_title(policy_name: str) -> str:
    return _POLICY_DISPLAY_NAMES.get(policy_name, policy_name.upper())


def _parse_csv_list(raw: str | None) -> list[str]:
    if raw is None:
        return []
    return [item.strip() for item in str(raw).split(",") if item.strip()]


def _parse_key_value_arg(raw: str | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in _parse_csv_list(raw):
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Expected KEY=VALUE item, got {item!r}")
        mapping[_normalize_policy_name(key)] = value.strip()
    return mapping


def _normalize_ego_algorithm(name: str) -> str:
    key = str(name).strip().lower()
    if not key:
        raise ValueError("Ego algorithm cannot be empty")
    normalized = _EGO_ALGORITHM_ALIASES.get(key)
    if normalized is None:
        supported = ", ".join(sorted(_EGO_ALGORITHM_BOOTSTRAP_MODULES))
        raise ValueError(f"Unsupported ego algorithm {name!r}. Supported values: {supported}")
    return normalized


def _assert_ego_algorithm_matches_config(ego_algorithm: str, ego_config: dict[str, Any], ego_config_path: Path) -> None:
    algorithm_key = _normalize_ego_algorithm(ego_algorithm)
    config_name = ego_config.get("policy_name") or ego_config.get("name")
    if not config_name:
        return
    config_algorithm = _normalize_ego_algorithm(str(config_name))
    if config_algorithm != algorithm_key:
        raise ValueError(
            "ego algorithm/config mismatch: "
            f"--ego-algorithm={ego_algorithm!r} but config at {ego_config_path} declares policy_name={config_name!r}. "
            "Please use matching algorithm/config to avoid plugin registry conflicts."
        )


def _bootstrap_ego_algorithm(ego_algorithm: str) -> None:
    algorithm_key = _normalize_ego_algorithm(ego_algorithm)
    modules = _EGO_ALGORITHM_BOOTSTRAP_MODULES[algorithm_key]
    errors: list[str] = []
    for module_name in modules:
        try:
            importlib.import_module(module_name)
            return
        except ModuleNotFoundError as exc:
            missing_name = getattr(exc, "name", "") or ""
            if missing_name and missing_name not in module_name:
                raise
            errors.append(f"{module_name}: {exc}")
    joined_errors = "; ".join(errors)
    raise ModuleNotFoundError(f"Failed to bootstrap ego algorithm {algorithm_key!r}. Tried modules: {joined_errors}")


def _resolve_named_fine_tuner_spec(ego_config: dict[str, Any], fine_tuner_name: str):
    cfg_copy = dict(ego_config)
    cfg_copy["ego_fine_tuner"] = fine_tuner_name
    ft_spec = resolve_fine_tuner_spec(cfg_copy)
    if ft_spec is None:
        raise ValueError(f"No fine-tuner spec found for {fine_tuner_name}")
    return ft_spec


def _resolve_policy_checkpoint(
    checkpoint_input: str | None,
    args: argparse.Namespace,
    ego_config: dict[str, Any],
    fine_tuner_name: str,
) -> Path:
    if checkpoint_input:
        ckpt_input = _repo_path(checkpoint_input)
        if ckpt_input.is_file():
            return ckpt_input
        if ckpt_input.is_dir():
            return _pick_latest_iteration_checkpoint(ckpt_input)
        raise FileNotFoundError(f"Invalid checkpoint path: {ckpt_input}")

    ft_run_dir = _build_ft_run_dir(args, ego_config, fine_tuner_name)
    return _pick_latest_iteration_checkpoint(ft_run_dir)


def _resolve_policy_eval_specs(args: argparse.Namespace, ego_config: dict[str, Any]) -> list[PolicyEvalSpec]:
    policy_names = [_normalize_policy_name(item) for item in _parse_csv_list(args.policies)]
    if not policy_names:
        policy_names = ["pretrained", _normalize_policy_name(args.ego_fine_tuner)]

    checkpoint_map = _parse_key_value_arg(args.policy_checkpoints)
    source_map = _parse_key_value_arg(args.policy_logits_sources)
    label_map = _parse_key_value_arg(args.policy_labels)

    non_pretrained = [name for name in policy_names if name != "pretrained"]
    pretrained_reference = _normalize_policy_name(
        args.pretrained_reference_policy or (non_pretrained[-1] if non_pretrained else args.ego_fine_tuner)
    )

    specs: list[PolicyEvalSpec] = []
    for policy_name in policy_names:
        title = label_map.get(policy_name, _default_policy_title(policy_name))
        if policy_name == "pretrained":
            ft_spec = _resolve_named_fine_tuner_spec(ego_config, pretrained_reference)
            specs.append(
                PolicyEvalSpec(
                    key="pretrained",
                    title=title,
                    source="checkpoint",
                    checkpoint_input=checkpoint_map.get("pretrained") or args.pretrained_checkpoint or ego_config["ckpt_path"],
                    fine_tuner_name=pretrained_reference,
                    override_params=ft_spec.override_params,
                )
            )
            continue

        ft_spec = _resolve_named_fine_tuner_spec(ego_config, policy_name)
        specs.append(
            PolicyEvalSpec(
                key=policy_name,
                title=title,
                source=source_map.get(policy_name) or ("snapshot" if policy_name == _normalize_policy_name(args.ego_fine_tuner) and args.current_logits_source == "snapshot" else "checkpoint"),
                checkpoint_input=checkpoint_map.get(policy_name) or (args.ft_checkpoint if policy_name == _normalize_policy_name(args.ego_fine_tuner) else None),
                fine_tuner_name=policy_name,
                override_params=ft_spec.override_params,
            )
        )
    return specs


def _future_points(trajs: np.ndarray) -> np.ndarray:
    trajs = np.asarray(trajs, dtype=np.float32)
    if trajs.ndim != 3 or trajs.shape[-1] != 2:
        raise ValueError(f"Expected trajectories with shape [N, T, 2], got {trajs.shape}")
    if trajs.shape[1] <= 1:
        return trajs
    start = trajs[:, :1, :]
    if np.allclose(trajs[:, :1, :], start[0:1], atol=1e-4, rtol=0.0):
        return trajs[:, 1:, :]
    return trajs


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.zeros_like(vec)
    return vec / norm


def _gaussian_smooth_1d(values: np.ndarray, sigma: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size <= 2 or sigma <= 1e-3:
        return values.copy()
    radius = int(max(3, round(4.0 * sigma)))
    kernel_x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (kernel_x / sigma) ** 2)
    kernel /= max(float(kernel.sum()), 1e-8)
    padded = np.pad(values, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _build_spatial_mode_order(trajs: np.ndarray) -> np.ndarray:
    future = _future_points(trajs)
    start = np.asarray(trajs[:, :1, :], dtype=np.float32)
    rel = future - start
    centroid = rel.mean(axis=1)
    terminal = rel[:, -1, :]
    forward = _normalize_vec(terminal.mean(axis=0))
    if not np.any(forward):
        forward = _normalize_vec(centroid.mean(axis=0))
    if not np.any(forward):
        forward = np.array([0.0, 1.0], dtype=np.float32)

    lateral = np.array([-forward[1], forward[0]], dtype=np.float32)
    lateral_profile = np.einsum("ntd,d->nt", rel, lateral)
    centroid_x = future.mean(axis=1)[:, 0]
    corr = 0.0
    if np.std(lateral_profile.mean(axis=1)) > 1e-6 and np.std(centroid_x) > 1e-6:
        corr = float(np.corrcoef(lateral_profile.mean(axis=1), centroid_x)[0, 1])
    if np.isfinite(corr) and corr < 0.0:
        lateral = -lateral
        lateral_profile = -lateral_profile

    longitudinal_profile = np.einsum("ntd,d->nt", rel, forward)
    weights = np.linspace(1.0, 2.6, future.shape[1], dtype=np.float32)
    weights /= max(float(weights.sum()), 1e-8)
    centered_weights = np.linspace(-1.0, 1.0, future.shape[1], dtype=np.float32)
    centered_weights /= max(float(np.abs(centered_weights).sum()), 1e-8)

    lateral_score = lateral_profile @ weights
    shape_score = lateral_profile @ centered_weights
    longitudinal_score = longitudinal_profile @ weights
    endpoint_score = lateral_profile[:, -1]
    return np.lexsort((longitudinal_score, shape_score, endpoint_score, lateral_score))


def _build_shared_spatial_order(*traj_sets: np.ndarray) -> np.ndarray:
    valid = [np.asarray(trajs, dtype=np.float32) for trajs in traj_sets if trajs is not None and len(trajs) > 0]
    if not valid:
        raise ValueError("At least one trajectory set is required to build a spatial order")
    reference = valid[0].copy()
    merged = 1
    for trajs in valid[1:]:
        if trajs.shape == reference.shape:
            reference += trajs
            merged += 1
    reference /= float(merged)
    return _build_spatial_mode_order(reference)


def _build_density_curve(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        return np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32)
    if y.size == 1:
        return np.array([0.0, 1.0], dtype=np.float32), np.array([y[0], y[0]], dtype=np.float32)

    x = np.arange(y.size, dtype=np.float32)
    dense_count = max(600, int(y.size * 12))
    x_dense = np.linspace(float(x[0]), float(x[-1]), dense_count, dtype=np.float32)
    y_interp = np.interp(x_dense, x, y).astype(np.float32)
    samples_per_mode = dense_count / max(y.size - 1, 1)
    sigma_modes = float(np.clip(y.size / 120.0, 1.1, 4.2))
    y_smooth = _gaussian_smooth_1d(y_interp, sigma=max(sigma_modes * samples_per_mode, 1.0))
    return x_dense, y_smooth


def _compute_density_peak(probs: np.ndarray, order: np.ndarray, trajs: np.ndarray) -> float:
    if len(order) != len(probs):
        order = _build_spatial_mode_order(trajs)
    ordered_probs = np.asarray(probs, dtype=np.float32)[order][::-1]
    _, y_dense = _build_density_curve(ordered_probs)
    if y_dense.size == 0:
        return 0.0
    return float(np.max(y_dense))


def _compute_shared_density_peak(policy_results: list[PolicyPlotResult], spatial_order: np.ndarray) -> float:
    peaks = [_compute_density_peak(result.probs, spatial_order, result.trajs) for result in policy_results]
    return max(max(peaks), 1e-8) if peaks else 1e-8


def _build_policy_colormap() -> mcolors.Colormap:
    # Prefer seaborn's perceptually smoother palette while keeping a pure-matplotlib fallback.
    return _POLICY_CMAP


def _remap_panel_probs_for_color(
    ordered_probs: np.ndarray,
    global_vmax: float,
    contrast_gamma: float = 0.82,
) -> np.ndarray:
    """Remap panel probabilities to improve visual contrast.

    Each panel is normalized by its own max so that panel-wise max probability
    always maps to the darkest color in the shared colorbar.
    """
    values = np.asarray(ordered_probs, dtype=np.float32)
    if values.size == 0:
        return values
    panel_max = float(np.max(values))
    if panel_max <= 1e-12:
        return np.zeros_like(values, dtype=np.float32)
    rel = np.clip(values / panel_max, 0.0, 1.0)
    rel = rel ** float(np.clip(contrast_gamma, 1e-3, 8.0))
    vmax = max(float(global_vmax), 1e-8)
    return rel * vmax


def _rescale_to_vmax(values: np.ndarray, vmax: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return arr
    peak = float(np.max(arr))
    if peak <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return arr * (float(vmax) / peak)


def _resolve_panel_distribution_config(panel_key: str | None) -> dict[str, tuple[float, float] | None]:
    base = dict(_PANEL_DISTRIBUTION_CONFIG["default"])
    if panel_key:
        custom = _PANEL_DISTRIBUTION_CONFIG.get(panel_key)
        if custom:
            base.update(custom)
    return base


def _resolve_optional_ratio(raw: tuple[float, float] | None) -> tuple[float, float] | None:
    if raw is None:
        return None
    if len(raw) < 2:
        return None
    r0 = float(np.clip(min(raw), 0.0, 1.0))
    r1 = float(np.clip(max(raw), 0.0, 1.0))
    if r1 <= r0:
        return None
    return r0, r1


def _prepare_colorbar_for_pdf(cbar) -> None:
    solids = getattr(cbar, "solids", None)
    if solids is not None:
        solids.set_edgecolor("face")
        solids.set_linewidth(0.0)
        solids.set_antialiased(False)
        solids.set_rasterized(True)


def _save_figure_png_pdf(fig: plt.Figure, output_path: Path, dpi: int = 320, cbar=None) -> tuple[Path, Path]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_path.with_suffix(".png")
    pdf_path = output_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    if cbar is not None:
        _prepare_colorbar_for_pdf(cbar)
    # PDF backend can produce severe axis/inset artifacts under tight bounding-box cropping.
    fig.savefig(pdf_path)
    return png_path, pdf_path


def _wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


def _world_to_egocentric_xy(xy: np.ndarray, ego_state: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float32)
    if xy.size == 0:
        return xy.copy()
    original_shape = xy.shape
    flat_xy = xy.reshape(-1, 2)
    ego_xy = np.asarray(ego_state[:2], dtype=np.float32)
    ego_heading = float(ego_state[2])
    relative = flat_xy - ego_xy
    cos_h = float(np.cos(ego_heading))
    sin_h = float(np.sin(ego_heading))
    rot_global_to_local = np.array([[cos_h, -sin_h], [sin_h, cos_h]], dtype=np.float32)
    ego_aligned = relative @ rot_global_to_local
    # Rotate once more so the ego heading is aligned with the vertical axis.
    ego_up = np.stack([-ego_aligned[:, 1], ego_aligned[:, 0]], axis=1)
    return ego_up.reshape(original_shape)


def _state_to_egocentric(state: np.ndarray, ego_state: np.ndarray) -> np.ndarray:
    state_arr = np.asarray(state, dtype=np.float32).copy()
    state_arr[:2] = _world_to_egocentric_xy(state_arr[:2][None, :], ego_state)[0]
    rel_heading = float(_wrap_angle(float(state_arr[2]) - float(ego_state[2])))
    state_arr[2] = float(_wrap_angle(rel_heading + np.pi / 2.0))
    return state_arr


def _iter_polygon_rings(polygon: Polygon | MultiPolygon | Any) -> list[np.ndarray]:
    rings: list[np.ndarray] = []
    geoms = polygon.geoms if isinstance(polygon, MultiPolygon) else [polygon]
    for geom in geoms:
        if not isinstance(geom, Polygon) or not geom.is_valid:
            continue
        x, y = geom.exterior.xy
        rings.append(np.stack([x, y], axis=1).astype(np.float32))
    return rings


def _add_policy_title(ax, title: str, panel_index: int) -> None:
    panel_tag = f"({chr(ord('a') + panel_index)})"
    ax.text(
        0.5,
        -0.15,
        f"{panel_tag} {title}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=18.5 if title.strip().upper() == "REINFORCE++" else 20,
        fontweight="regular",
        fontfamily="Times New Roman",
        color="#000000",
        clip_on=False,
        zorder=4.0,
    )


def _plot_density_panel(
    ax,
    probs: np.ndarray,
    trajs: np.ndarray,
    order: np.ndarray,
    cmap,
    norm: mcolors.Normalize,
    title: str,
    panel_key: str,
    shared_peak: float,
    peak_fill_ratio: float = 0.5,
) -> None:
    ax.set_axis_off()

    card = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle="round,pad=0.012,rounding_size=0.04",
        transform=ax.transAxes,
        facecolor="#faf9fc",
        edgecolor="#e3dfea",
        linewidth=0.95,
        alpha=0.95,
        zorder=0.1,
    )
    ax.add_patch(card)

    ax.text(
        0.06,
        0.90,
        "Policy distribution",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=12,
        color="#655D58",
        zorder=1.0,
    )
    ax.text(
        0.94,
        0.90,
        title,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=12,
        fontweight="semibold" if title.strip().upper() == "CRAFT" else "medium",
        color="#000000",
        zorder=1.0,
    )
    ax.plot(
        [0.06, 0.94],
        [0.80, 0.80],
        transform=ax.transAxes,
        color="#E4DDD2",
        linewidth=0.8,
        alpha=0.92,
        solid_capstyle="round",
        zorder=1.0,
    )

    inset = inset_axes(
        ax,
        width="100%",
        height="100%",
        loc="lower left",
        bbox_to_anchor=(0.07, 0.18, 0.86, 0.80),
        bbox_transform=ax.transAxes,
        borderpad=0.0,
    )
    inset.set_facecolor("none")
    if len(order) != len(probs):
        order = _build_spatial_mode_order(trajs)
    ordered_probs = np.asarray(probs, dtype=np.float32)[order][::-1]
    global_vmax = float(getattr(norm, "vmax", 1.0) or 1.0)
    color_probs = _remap_panel_probs_for_color(ordered_probs, global_vmax=global_vmax)
    x_dense, y_dense = _build_density_curve(ordered_probs)
    full_xmin = float(x_dense[0]) if x_dense.size else 0.0
    full_xmax = float(x_dense[-1]) if x_dense.size else 1.0
    if abs(full_xmax - full_xmin) < 1e-6:
        full_xmax = full_xmin + 1.0

    panel_cfg = _resolve_panel_distribution_config(panel_key)
    xlim_ratio = _resolve_optional_ratio(panel_cfg.get("xlim_ratio", (0.0, 1.0)))
    if xlim_ratio is None:
        xlim_r0, xlim_r1 = 0.0, 1.0
    else:
        xlim_r0, xlim_r1 = xlim_ratio

    full_span = full_xmax - full_xmin
    xmin = full_xmin + xlim_r0 * full_span
    xmax = full_xmin + xlim_r1 * full_span
    if abs(xmax - xmin) < 1e-6:
        xmax = xmin + 1.0

    safe_ratio = float(np.clip(peak_fill_ratio, 1e-3, 0.98))
    ymax = max(float(shared_peak) / safe_ratio, 1e-6)

    inset.set_xlim(xmin, xmax)
    inset.set_ylim(0.0, ymax)

    x_span = xmax - xmin
    original_ratio = _resolve_optional_ratio(panel_cfg.get("original_ratio", (0.005, 0.2)))
    fine_tuned_ratio = _resolve_optional_ratio(panel_cfg.get("fine_tuned_ratio"))
    marker_anchor = float(shared_peak)
    marker_top = marker_anchor + 0.22 * ymax
    marker_mid = marker_anchor + 0.05 * ymax
    marker_bottom = max(0.0, marker_top - 0.22 * ymax)

    clip_vertices = np.column_stack(
        [
            np.concatenate([[x_dense[0]], x_dense, [x_dense[-1]]]),
            np.concatenate([[0.0], y_dense, [0.0]]),
        ]
    )
    clip_patch = PathPatch(MplPath(clip_vertices), facecolor="none", edgecolor="none")
    inset.add_patch(clip_patch)

    x_modes = np.arange(len(color_probs), dtype=np.float32)
    if len(color_probs) == 0:
        x_gradient = np.zeros((1, 2), dtype=np.float32)
    elif len(color_probs) == 1:
        x_gradient = np.full((1, 2), float(color_probs[0]), dtype=np.float32)
    else:
        x_gradient_values = np.interp(x_dense, x_modes, color_probs).astype(np.float32)
        x_gradient_values = _gaussian_smooth_1d(x_gradient_values, sigma=max(len(x_gradient_values) / 120.0, 3.0))
        # Keep panel max exactly aligned with colorbar darkest color after smoothing.
        x_gradient_values = _rescale_to_vmax(x_gradient_values, global_vmax)
        x_gradient = x_gradient_values[None, :]

    inset.fill_between(
        x_dense,
        0.0,
        y_dense,
        color=cmap(norm(float(np.mean(color_probs)))) if color_probs.size else cmap(norm(0.0)),
        alpha=0.13,
        zorder=0.9,
    )

    gradient_img = inset.imshow(
        x_gradient,
        extent=(xmin, xmax, 0.0, ymax),
        origin="lower",
        aspect="auto",
        cmap=cmap,
        norm=norm,
        alpha=1.0,
        zorder=1.0,
    )
    gradient_img.set_clip_path(clip_patch)

    if x_dense.size >= 2:
        points = np.column_stack([x_dense, y_dense]).reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        line_values = 0.5 * (x_gradient[0, :-1] + x_gradient[0, 1:])
        line = LineCollection(segments, cmap=cmap, norm=norm)
        line.set_array(line_values)
        line.set_linewidth(2.0)
        line.set_alpha(0.98)
        line.set_zorder(2.2)
        inset.add_collection(line)

    if original_ratio is not None:
        left_turn_x0 = xmin + original_ratio[0] * x_span
        left_turn_x1 = xmin + original_ratio[1] * x_span
        for x_marker in (left_turn_x0, left_turn_x1):
            inset.plot(
                [x_marker, x_marker],
                [marker_bottom, marker_top],
                color="#8C8C8C",
                linewidth=0.8,
                alpha=0.9,
                zorder=2.7,
                solid_capstyle="butt",
            )
        inset.annotate(
            "",
            xy=(left_turn_x1, marker_mid),
            xytext=(left_turn_x0, marker_mid),
            arrowprops=dict(arrowstyle="<->", color="#7F7F7F", lw=0.6, alpha=0.95),
            zorder=2.8,
        )
        inset.text(
            0.5 * (left_turn_x0 + left_turn_x1),
            marker_mid + 0.04 * ymax,
            "Accelerating",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#7A7A7A",
            zorder=2.9,
        )

    if fine_tuned_ratio is not None:
        fine_tuned_x0 = xmin + fine_tuned_ratio[0] * x_span
        fine_tuned_x1 = xmin + fine_tuned_ratio[1] * x_span
        for x_marker in (fine_tuned_x0, fine_tuned_x1):
            inset.plot(
                [x_marker, x_marker],
                [marker_bottom, marker_top],
                color="#8C8C8C",
                linewidth=0.8,
                alpha=0.9,
                zorder=2.7,
                solid_capstyle="butt",
            )
        inset.annotate(
            "",
            xy=(fine_tuned_x1, marker_mid),
            xytext=(fine_tuned_x0, marker_mid),
            arrowprops=dict(arrowstyle="<->", color="#7F7F7F", lw=0.6, alpha=0.95),
            zorder=2.8,
        )
        inset.text(
            0.5 * (fine_tuned_x0 + fine_tuned_x1),
            marker_mid + 0.04 * ymax,
            "Braking",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#7A7A7A",
            zorder=2.9,
        )

    inset.plot(x_dense, y_dense, color="#F6EDFF", linewidth=0.95, alpha=0.7, zorder=2.4)
    inset.axhline(0.0, color="#B8ADC9", linewidth=0.8, alpha=0.56, zorder=0.6)
    inset.set_xticks([])
    inset.set_yticks([])
    inset.tick_params(length=0)
    for spine in inset.spines.values():
        spine.set_visible(False)

    stats = [
        "Left-turn",
        "Straight",
        "Right-turn",
    ]
    for x, label in zip([0.14, 0.50, 0.86], stats):
        ax.text(
            x,
            0.02,
            label,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=12,
            color="#7B726B",
            zorder=1.0,
        )


def _finalize_axis(ax, xlim: tuple[float, float], ylim: tuple[float, float], title: str) -> None:
    del title
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def _plot_box(
    ax,
    state: np.ndarray,
    facecolor: str,
    edgecolor: str,
    alpha: float,
    zorder: float,
    arrow_scale: float = 0.7,
    draw_arrow: bool = True,
    arrow_zorder: float | None = None,
    arrow_color: str = "white",
) -> None:
    x, y, heading, _, _, _, width, length = state
    diag = float(np.hypot(length, width))
    theta = float(np.arctan2(width, length))
    px = x - (diag / 2.0) * np.cos(heading + theta)
    py = y - (diag / 2.0) * np.sin(heading + theta)
    ax.add_patch(
        Rectangle(
            (px, py),
            length,
            width,
            angle=np.degrees(heading),
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.1,
            alpha=alpha,
            zorder=zorder,
        )
    )
    if draw_arrow:
        vec = arrow_scale * length * np.array([np.cos(heading), np.sin(heading)])
        if arrow_zorder is None:
            arrow_zorder = zorder + 0.1
        ax.arrow(x, y, vec[0], vec[1], color=arrow_color, head_width=0.5, linewidth=3.0, zorder=arrow_zorder)


def _plot_line_with_endpoint(
    ax,
    xy: np.ndarray,
    color,
    linewidth: float,
    alpha: float,
    zorder: float,
    linestyle: str = "-",
) -> None:
    n = int(xy.shape[0])
    if n == 0:
        return
    ax.plot(
        xy[:, 0],
        xy[:, 1],
        color=color,
        linewidth=linewidth,
        alpha=alpha,
        zorder=zorder,
        linestyle=linestyle,
    )


def _get_polyline_arc_length(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float32)
    if len(xy) <= 1:
        return np.zeros(len(xy), dtype=np.float32)
    diff = xy[1:] - xy[:-1]
    displacement = np.sqrt(np.sum(diff**2, axis=1))
    return np.concatenate([np.zeros(1, dtype=np.float32), np.cumsum(displacement)], axis=0)


def _interpolate_polyline(xy: np.ndarray, n_points: int = 64) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float32)
    if len(xy) <= 2:
        return xy.copy()
    arc = _get_polyline_arc_length(xy)
    total_length = float(arc[-1])
    if total_length <= 1e-6:
        return xy.copy()
    steps = np.linspace(0.0, total_length, n_points, dtype=np.float32)
    out = np.empty((n_points, 2), dtype=np.float32)
    out[:, 0] = np.interp(steps, arc, xy[:, 0])
    out[:, 1] = np.interp(steps, arc, xy[:, 1])
    return out


def _plot_top_one_trajectory(ax, xy: np.ndarray, zorder: float = 5.0) -> None:
    xy = _interpolate_polyline(xy, n_points=64)
    n = int(xy.shape[0])
    if n < 2:
        return

    ax.plot(
        xy[:, 0],
        xy[:, 1],
        color=_TOP_ONE_COLOR,
        linewidth=4.2,
        alpha=0.98,
        zorder=zorder,
        solid_capstyle="round",
        solid_joinstyle="round",
    )

    end = xy[-1]
    diff = xy[-1] - xy[-2]
    diff_norm = float(np.linalg.norm(diff))
    if diff_norm <= 1e-6:
        return
    direction = diff / diff_norm
    ax.quiver(
        end[0],
        end[1],
        direction[0],
        direction[1],
        angles="xy",
        scale_units="xy",
        scale=0.4,
        width=0.014,
        headwidth=2.0,
        headlength=2.8,
        headaxislength=3.0,
        minlength=0.2,
        color=[_TOP_ONE_COLOR],
        alpha=0.98,
        zorder=zorder + 0.22,
    )


def _draw_scene(ax, adv_info: dict[str, Any], ego_state: np.ndarray, others_states: np.ndarray, route_xy: np.ndarray | None) -> None:
    for item in adv_info.get("map_polygons", {}).values():
        polygon = item.get("polygon")
        if polygon is None:
            continue
        color = "#DDDDDD"
        for ring in _iter_polygon_rings(polygon):
            ring_ego = _world_to_egocentric_xy(ring[:, :2], ego_state)
            ax.add_patch(
                MplPolygon(
                    ring_ego,
                    closed=True,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.45 if item.get("global_route_lane", False) else 0.62,
                    zorder=0.3,
                )
            )
        centerline = item.get("centerline")
        if centerline is not None:
            centerline = np.stack(centerline.xy, axis=1) if hasattr(centerline, "xy") else np.asarray(centerline)
            if centerline.ndim == 2 and centerline.shape[0] >= 2 and centerline.shape[1] >= 2:
                centerline = _world_to_egocentric_xy(centerline[:, :2], ego_state)
                ax.plot(centerline[:, 0], centerline[:, 1], color="#B6B6B6", linewidth=0.7, linestyle="--", alpha=0.5, zorder=0.7)

    if route_xy is not None and len(route_xy) > 1:
        route_xy = _world_to_egocentric_xy(route_xy[:, :2], ego_state)
        _plot_line_with_endpoint(
            ax,
            route_xy,
            color="#3E5B77",
            linewidth=2.0,
            alpha=0.9,
            zorder=1.0,
            linestyle=(0, (4, 2)),
        )

    _plot_box(ax, _state_to_egocentric(ego_state, ego_state), "#D0553B", "#8F2C1F", 0.92, 4.0, draw_arrow=False)
    for state in others_states:
        state_arr = _state_to_egocentric(state, ego_state)
        width = float(state_arr[6])
        length = float(state_arr[7])
        if width < 2.0 and length < 2.0:
            _plot_box(ax, state_arr, "#D0553B", "#8F2C1F", 0.74, 6.0, arrow_scale=1.5, arrow_color="#A35045")
        else:
            _plot_box(ax, state_arr, "#3164A6", "#1E3B60", 0.74, 3.2, arrow_scale=0.7, arrow_color="#4A6588")


def _plot_distribution(scene_ax, panel_ax, title: str, panel_key: str, probs: np.ndarray, trajs: np.ndarray, norm: mcolors.Normalize, adv_info: dict[str, Any], ego_state: np.ndarray, others_states: np.ndarray, route_xy: np.ndarray | None, render_top_k: int, rank_top_k: int, spatial_order: np.ndarray, panel_index: int, shared_density_peak: float) -> None:
    del rank_top_k
    _draw_scene(scene_ax, adv_info, ego_state, others_states, route_xy)
    cmap = _build_policy_colormap()
    candidate_linewidth = 2.5
    trajs_ego = _world_to_egocentric_xy(trajs, ego_state)
    order = np.argsort(probs)
    render_indices = order[-min(render_top_k, len(probs)) :]
    render_indices = render_indices[np.argsort(probs[render_indices])]
    top_idx = int(np.argmax(probs))
    max_prob = float(max(probs.max(), 1e-8))

    for idx in render_indices:
        weight = float(probs[idx] / max_prob)
        color = cmap(norm(probs[idx]))
        _plot_line_with_endpoint(
            scene_ax,
            trajs_ego[idx],
            color=color,
            linewidth=candidate_linewidth,
            alpha=0.08 + 0.78 * weight**0.65,
            zorder=1.5 + weight,
        )

    _plot_top_one_trajectory(scene_ax, trajs_ego[top_idx], zorder=5.0)
    _plot_density_panel(
        panel_ax,
        probs,
        trajs,
        spatial_order,
        cmap,
        norm,
        title=title,
        panel_key=panel_key,
        shared_peak=shared_density_peak,
    )
    _add_policy_title(panel_ax, title, panel_index)

    scene_ax.set_xticks([])
    scene_ax.set_yticks([])


def _plot_figure(
    output_path: Path,
    adv_info: dict[str, Any],
    ego_state: np.ndarray,
    others_states: np.ndarray,
    route_xy: np.ndarray | None,
    policy_results: list[PolicyPlotResult],
    args: argparse.Namespace,
) -> None:
    if not policy_results:
        raise ValueError("At least one policy result is required for plotting")

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 11,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "axes.edgecolor": "#8D8A83",
            "axes.linewidth": 0.9,
            "legend.frameon": False,
        }
    )

    span = max(float(args.scene_span), 12.0)
    xlim = (-span / 2.0, span / 2.0)
    ylim = (-span / 2.0, span / 2.0)

    num_policies = len(policy_results)
    fig_width = max(12.0, 4.75 * num_policies + 1.0)
    fig = plt.figure(figsize=(fig_width, 7.15))
    gs = fig.add_gridspec(2, num_policies, height_ratios=[5.0, 1.55], hspace=0.02, wspace=0.055 if num_policies > 3 else 0.048)
    scene_axes = np.asarray([fig.add_subplot(gs[0, idx]) for idx in range(num_policies)], dtype=object)
    panel_axes = np.asarray([fig.add_subplot(gs[1, idx]) for idx in range(num_policies)], dtype=object)
    fig.subplots_adjust(left=0.03, right=0.95, top=0.88, bottom=0.12)
    cmap = _build_policy_colormap()
    norm = mcolors.PowerNorm(
        gamma=1.15,
        vmin=0.0,
        vmax=max(max(float(result.probs.max()) for result in policy_results), 1e-6),
    )
    spatial_order = _build_shared_spatial_order(*[result.trajs for result in policy_results])
    shared_density_peak = _compute_shared_density_peak(policy_results, spatial_order)

    for panel_index, (scene_ax, panel_ax, result) in enumerate(zip(scene_axes, panel_axes, policy_results)):
        _plot_distribution(
            scene_ax,
            panel_ax,
            result.title,
            result.key,
            result.probs,
            result.trajs,
            norm,
            adv_info,
            ego_state,
            others_states,
            route_xy,
            args.render_top_k,
            args.rank_top_k,
            spatial_order,
            panel_index,
            shared_density_peak,
        )
        _finalize_axis(scene_ax, xlim, ylim, result.title)

    # Keep panel and scene widths consistent even when scene uses equal aspect.
    fig.canvas.draw()
    for scene_ax, panel_ax in zip(scene_axes, panel_axes):
        scene_pos = scene_ax.get_position()
        panel_pos = panel_ax.get_position()
        panel_ax.set_position([scene_pos.x0, panel_pos.y0, scene_pos.width, panel_pos.height])

    cbar = fig.colorbar(
        matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=scene_axes.tolist() + panel_axes.tolist(),
        fraction=0.02,
        pad=0.008,
    )
    cbar.set_label("Mode probability", fontsize=14, labelpad=10)
    cbar.set_ticks([])
    cbar.ax.tick_params(length=0)
    fig.canvas.draw()
    axes_positions = [ax.get_position() for ax in list(scene_axes) + list(panel_axes)]
    cbar_pos = cbar.ax.get_position()
    y0 = min(pos.y0 for pos in axes_positions)
    y1 = max(pos.y1 for pos in axes_positions)
    cbar.ax.set_position([cbar_pos.x0, y0, cbar_pos.width, y1 - y0])

    # Colorbar placement may shift subplot geometry; enforce panel width again.
    fig.canvas.draw()
    for scene_ax, panel_ax in zip(scene_axes, panel_axes):
        scene_pos = scene_ax.get_position()
        panel_pos = panel_ax.get_position()
        panel_ax.set_position([scene_pos.x0, panel_pos.y0, scene_pos.width, panel_pos.height])

    png_path, pdf_path = _save_figure_png_pdf(fig, output_path, dpi=320, cbar=cbar)
    plt.close(fig)
    return png_path, pdf_path


def run(args: argparse.Namespace) -> Path:
    resolved_snapshot = _resolve_snapshot(args.snapshot)
    snapshot = FrozenEgoRolloutBuffer.from_disk(resolved_snapshot.as_posix())
    obs_list = snapshot.get_key_data("ego_obs")
    if not obs_list:
        raise RuntimeError("Snapshot has no ego_obs")
    if not (0 <= args.scenario_index < len(obs_list)):
        raise IndexError(f"scenario_index {args.scenario_index} exceeds snapshot length {len(obs_list)}")
    obs = obs_list[args.scenario_index]

    ego_config_path = _resolve_ego_config_path(args)
    ego_config = _load_ego_config(args, snapshot.buffer_capacity, ego_config_path)
    _assert_ego_algorithm_matches_config(args.ego_algorithm, ego_config, ego_config_path)
    _bootstrap_ego_algorithm(args.ego_algorithm)
    policy_specs = _resolve_policy_eval_specs(args, ego_config)
    if not policy_specs:
        raise ValueError("No policies resolved for plotting")
    reference_spec = next((spec for spec in policy_specs if spec.fine_tuner_name is not None), None)
    if reference_spec is None:
        raise ValueError("Unable to resolve a reference policy for decoder/model construction")
    reference_ft_spec = _resolve_named_fine_tuner_spec(ego_config, reference_spec.fine_tuner_name)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    adv_info, ego_state, others_states, route_xy = _extract_scene(obs)
    decoder = build_feature_decoder(reference_ft_spec.config.get("feature_decoder_type", "compressed_image"), _repo_path(ego_config["config_path"]).as_posix())
    feature_batch = _decode_feature(obs, decoder, device)
    logger = _Logger()

    temperature = args.temperature if args.temperature is not None else float(ego_config.get("temperature", 1.0))
    policy_results: list[PolicyPlotResult] = []
    for spec in policy_specs:
        actor_output = None
        if spec.source == "checkpoint":
            if spec.fine_tuner_name is None:
                raise ValueError(f"Policy {spec.key} requires a fine-tuner reference for checkpoint loading")
            ckpt_path = _resolve_policy_checkpoint(spec.checkpoint_input, args, ego_config, spec.fine_tuner_name)
            actor = _build_actor(ego_config, spec.override_params)
            load_actor_weights_from_checkpoint(actor, ckpt_path, logger)
            actor.to(device).eval()
            actor_output = _forward(actor, feature_batch)

        probs, trajs = _extract_policy(actor_output, adv_info, temperature, spec.source, args.ego_algorithm)
        policy_results.append(PolicyPlotResult(key=spec.key, title=spec.title, probs=probs, trajs=trajs))

    output_path = _repo_path(args.output_dir) / (
        args.output_name
        or f"{args.ego_algorithm}_{resolved_snapshot.stem}_scene{args.scenario_index}.png"
    )
    png_path, pdf_path = _plot_figure(output_path, adv_info, ego_state, others_states, route_xy, policy_results, args)
    print(f"[INFO] Saved PNG: {png_path.resolve()}")
    print(f"[INFO] Saved PDF: {pdf_path.resolve()}")
    return png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot multiple policy distributions on one snapshot scene")
    parser.add_argument("--snapshot", type=str, default="data/rollout_data/test/turnwalker.pkl")
    parser.add_argument("--scenario-index", type=int, default=85)
    parser.add_argument(
        "--ego-config",
        type=str,
        default=None,
        help="Optional ego config yaml path. If omitted, auto-select by --ego-algorithm.",
    )
    parser.add_argument(
        "--ego-algorithm",
        type=str,
        default="sparsedrive_scorer",
        help="Ego E2E algorithm bootstrap. Supported: sparsedrive_scorer, hip_ad.",
    )
    parser.add_argument("--ego-fine-tuner", type=str, default="craft")
    parser.add_argument(
        "--policies",
        type=str,
        default="pretrained,reinforce_plus,ppo,grpo,craft",
        help="Comma-separated policy list. Supported names include pretrained, reinforce_plus, ppo, grpo, craft.",
    )
    parser.add_argument(
        "--policy-checkpoints",
        type=str,
        default="",
        help="Optional comma-separated KEY=PATH overrides for checkpoints or run directories, e.g. 'ppo=/path/to/run,craft=/path/to.ckpt'.",
    )
    parser.add_argument(
        "--policy-logits-sources",
        type=str,
        default="",
        help="Optional comma-separated KEY=SOURCE overrides where SOURCE is checkpoint or snapshot. Pretrained is always checkpoint.",
    )
    parser.add_argument(
        "--policy-labels",
        type=str,
        default="",
        help="Optional comma-separated KEY=LABEL display-name overrides, e.g. 'reinforce_plus=REINFORCE++,craft=CRAFT'.",
    )
    parser.add_argument(
        "--pretrained-reference-policy",
        type=str,
        default="craft",
        help="Fine-tuner whose architecture/override params should be used to render the pretrained checkpoint.",
    )
    parser.add_argument("--cbv-policy-name", type=str, default="scenario")
    parser.add_argument("--route-name", type=str, default="bench2drive220")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--ft-checkpoint",
        type=str,
        default=None,
        help="Optional fine-tuned checkpoint file or run directory. If omitted, auto-resolve run directory and pick the largest iteration checkpoint.",
    )
    parser.add_argument("--pretrained-checkpoint", type=str, default=None)
    parser.add_argument("--current-logits-source", choices=("checkpoint", "snapshot"), default="checkpoint")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--render-top-k", type=int, default=32)
    parser.add_argument("--rank-top-k", type=int, default=32)
    parser.add_argument("--scene-span", type=float, default=35.0, help="Square scene span in meters; centered at ego state")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="assets/policy_distribution")
    parser.add_argument("--output-name", type=str, default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
