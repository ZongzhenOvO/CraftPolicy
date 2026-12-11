from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
import importlib
import os
from pathlib import Path
from typing import Dict, List, Optional

import copy

import gc
import re
import xml.etree.ElementTree as ET
import torch
import torch.distributed as dist
import wandb
import json

import hydra
import hydra._internal.instantiate._instantiate2
from lightning.pytorch.utilities import rank_zero_only
from mmcv import Config
from mmcv.models.builder import build_model

from rift.ego.b2d.utils.config_utils import override_cfg
from rift.ego.fine_tuner.training_builder import TrainingEngine, build_training_engine
from rift.ego.fine_tuner.utils import parse_trainable_rules
from rift.gym_carla.buffer.ego_rollout_buffer import EgoRolloutBuffer
from rift.util.logger import Logger

instantiate = hydra._internal.instantiate._instantiate2.instantiate


class FineTuner(ABC):
    name = 'base_finetuner'
    _REF_SCENARIO_COUNT = 220.0
    _REF_TRAIN_ITERS = 20

    def __init__(
        self,
        config: Dict,
        ft_config: Dict,
        logger: Logger,
        extra_hydra_overrides: List[str] = [],
    ):
        self.config = config
        self.logger = logger
        self.ft_config = ft_config
        self._frame_rate = config['frame_rate']
        self.root_dir = config['ROOT_DIR']
        self.temperature = self.config['temperature']
        self.sim_reward_model = self.ft_config['sim_reward_model']

        self.config_path = self.ft_config['ft_config_path']
        self.config_name = self.ft_config['ft_config_name']

        self.use_kl_term = self.ft_config['use_kl_term']
        self.pretrained_model_path = self.config['ckpt_path']
        self.batch_size = self.config['batch_size']

        self.feature_decoder_type = self.ft_config['feature_decoder_type']

        self.ft_trainable_layers = self.ft_config['trainable_layers']
        self.model_path = Path(self.root_dir) / config['model_path']
        self.ego_model_name = logger.ego_model_name

        hydra.initialize(config_path=self.config_path, version_base=None)
        mm_config_path = (self.root_dir / self.config['config_path']).resolve()
        overrides = [
            f"+output_dir={self.logger.output_dir}",
            f"custom_trainer.params.frame_rate={self._frame_rate}",
            f"custom_trainer.params.use_kl_term={self.use_kl_term}",
            f"custom_trainer.params.temperature={self.temperature}",
            f"custom_trainer.trainable_layers={self.ft_trainable_layers}",
            f"+name={self.logger.output_dir.name}",
            f"datamodule.mm_config_path={json.dumps(mm_config_path.as_posix())}",
            f"datamodule.fwd_sim.reward_model={self.sim_reward_model}",  # align the forward sim reward type with ego reward type
            f"datamodule.feature_decoder_type={self.feature_decoder_type}",
            f"datamodule.train_batch_size={self.batch_size}",
            f"datamodule.val_batch_size={self.batch_size}"
        ]
        overrides.extend(extra_hydra_overrides)

        self.cfg = hydra.compose(config_name=self.config_name, overrides=overrides)
        self._configure_ddp_guardrails()
        self.params = self.cfg.custom_trainer.params
        self.initial_lr = self.params.lr
        self.final_min_lr = self.params.min_lr
        self.pretrained_ema_decay = self.params.pretrained_ema_decay
        self.dataset_scenario_count = self._infer_dataset_scenario_count(self.config)
        self.train_repetitions = max(1, int(self.config['train_repetitions']))
        self.total_target_scenarios = self.dataset_scenario_count * self.train_repetitions

        # set lr schedule
        self.lr_schedule_steps = max(
            int(round(self.total_target_scenarios * self._REF_TRAIN_ITERS / self._REF_SCENARIO_COUNT)),
            1,
        )
        lr_span = self.initial_lr - self.final_min_lr
        self.lr_schedule = [
            self.initial_lr - lr_span * (i / self.lr_schedule_steps)
            for i in range(self.lr_schedule_steps + 1)
        ]
        self.lr_schedule[-1] = self.final_min_lr

        self.actor_model = self._build_actor_model()
        self.train_model = None
        self.checkpoint: Optional[str] = None
        self.current_iteration = 0
        # keep a frozen teacher actor for distillation (reverse KL) in every fine-tuner
        self.pretrained_actor_model = copy.deepcopy(self.actor_model)


    @abstractmethod
    def build_train_model(self):
        ...

    def set_buffer(self, buffer, total_routes):
        self.buffer: EgoRolloutBuffer = buffer

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _model_dir(self) -> Path:
        return self.model_path / self.ego_model_name if self.ego_model_name else self.model_path

    @staticmethod
    def _extract_iteration_from_ckpt_name(path: Path) -> Optional[int]:
        match = re.search(r"iteration=(\d+)", path.stem)
        return int(match.group(1)) if match else None

    def _latest_finetuned_checkpoint(self) -> Optional[Path]:
        load_dir = self._model_dir()
        episode_files = list(load_dir.glob('*.ckpt'))
        if not episode_files:
            return None

        def _sort_key(file: Path) -> int:
            iteration = self._extract_iteration_from_ckpt_name(file)
            return iteration if iteration is not None else -1

        return max(episode_files, key=_sort_key)

    def _refresh_checkpoint_pointer_from_disk(self, reason: str = '') -> bool:
        latest_file = self._latest_finetuned_checkpoint()
        if latest_file is None:
            return False

        latest_iter = self._extract_iteration_from_ckpt_name(latest_file)
        self.checkpoint = latest_file.as_posix()
        if latest_iter is not None:
            self.current_iteration = max(self.current_iteration, latest_iter)

        if reason:
            self.logger.log(
                f">> Resolved checkpoint pointer from disk ({reason}): {latest_file.name}",
                'yellow',
            )
        return True

    def _configure_ddp_guardrails(self) -> None:
        """
        Add fail-fast defaults for multi-GPU DDP runs to avoid silent infinite hangs
        at NCCL synchronization points.

        These are environment defaults only; user-exported values still take precedence.
        """
        trainer_params = self.cfg.lightning.trainer.params
        strategy = str(trainer_params.get('strategy', 'auto')).lower()
        devices = trainer_params.get('devices', 1)

        try:
            device_count = int(devices)
        except (TypeError, ValueError):
            # For list-like devices (e.g. [0,1,2]), keep guardrails enabled.
            device_count = 2

        is_ddp = 'ddp' in strategy and device_count > 1
        if not is_ddp:
            return

        timeout_sec = int(os.environ.get('PLANSYNTH_DDP_TIMEOUT_SECONDS', '1800'))
        ddp_env_defaults = {
            'TORCH_NCCL_ASYNC_ERROR_HANDLING': '1',
            'NCCL_ASYNC_ERROR_HANDLING': '1',
            'NCCL_BLOCKING_WAIT': '1',
            'NCCL_TIMEOUT': str(timeout_sec),
        }
        for key, value in ddp_env_defaults.items():
            os.environ.setdefault(key, value)

        self.logger.log(
            (
                f"DDP guardrails enabled "
                f"(NCCL_TIMEOUT={os.environ.get('NCCL_TIMEOUT')}, "
                f"NCCL_BLOCKING_WAIT={os.environ.get('NCCL_BLOCKING_WAIT')}, "
                f"NCCL_ASYNC_ERROR_HANDLING={os.environ.get('NCCL_ASYNC_ERROR_HANDLING')})"
            ),
            color='yellow',
        )

    @staticmethod
    def _infer_dataset_scenario_count(config: Dict) -> int:
        """
        Infer dataset size by parsing the configured routes XML and counting <route>.
        Falls back to the reference dataset size if parsing fails.
        """
        route_name = str(config.get('route_name', '')).strip()
        route_dir_prefix = str(config.get('route_dir_prefix', '')).strip()

        route_file = Path(route_name)
        if route_file.suffix != '.xml':
            route_file = route_file.with_suffix('.xml')

        root_dir = Path(config.get('ROOT_DIR', '.'))
        route_dir = Path(route_dir_prefix)
        if not route_dir.is_absolute():
            route_dir = root_dir / route_dir

        if route_file.is_absolute():
            route_path = route_file
        elif route_file.parent != Path('.'):
            route_path = root_dir / route_file
        else:
            route_path = route_dir / route_file
        try:
            tree = ET.parse(route_path)
            route_count = len(tree.getroot().findall('route'))
            return route_count if route_count > 0 else int(FineTuner._REF_SCENARIO_COUNT)
        except Exception:
            return int(FineTuner._REF_SCENARIO_COUNT)

    def _ema_update_pretrained_actor(self, model):
        pretrained_actor = getattr(model, 'pretrained_actor', None)
        actor = getattr(model, 'actor', None)
        if pretrained_actor is None or actor is None:
            return

        # Only touch the actor parameters that are marked trainable in ft_config (prefixed by "actor.").
        patterns = parse_trainable_rules(self.ft_trainable_layers)
        actor_patterns = [
            (pfx[len('actor.'):], sub)
            for pfx, sub in patterns
            if pfx.startswith('actor.')
        ]

        decay = self.pretrained_ema_decay
        with torch.no_grad():
            target_state = pretrained_actor.state_dict()
            source_state = actor.state_dict()
            for key, target_val in target_state.items():
                source_val = source_state.get(key)
                if (
                    source_val is None
                    or not torch.is_floating_point(target_val)
                    or target_val.shape != source_val.shape
                    or not any(key.startswith(pfx) and (not sub or sub in key) for pfx, sub in actor_patterns)
                ):
                    continue
                target_state[key] = target_val.mul(decay).add(source_val, alpha=1 - decay)

            pretrained_actor.load_state_dict(target_state, strict=True)

    def _load_pretrained_actor_weights(self):
        if self.pretrained_actor_model is None:
            self.logger.log('>> Pretrained actor model not initialized.', 'red')
            return

        pretrained_path = Path(self.pretrained_model_path)
        if not pretrained_path.exists():
            self.logger.log(f'>> Pretrained checkpoint not found: {pretrained_path}', 'red')
            return

        if pretrained_path.suffix == '.ckpt':
            ckpt = torch.load(pretrained_path.as_posix(), map_location='cpu')
            state_dict = ckpt.get('state_dict', ckpt)
            # parse out only the pretrained actor weights
            pretrained_actor_state = {
                key.replace("model.pretrained_actor.", ""): value
                for key, value in state_dict.items()
                if key.startswith("model.pretrained_actor.")
            }
            if not pretrained_actor_state:
                raise ValueError(f"No pretrained actor weights found inside {pretrained_path}")
            missing, unexpected = self.pretrained_actor_model.load_state_dict(pretrained_actor_state, strict=False)

            self.logger.log(
                f'>> Loaded pretrained actor weights from .ckpt for KL term, missing={len(missing)}, unexpected={len(unexpected)}',
                color='green'
            )
        elif pretrained_path.suffix == '.pth':
            # load manually: mmcv's loader expects a logger exposing ``warning``
            ckpt = torch.load(pretrained_path.as_posix(), map_location='cpu')
            state_dict = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
            state_dict = {k: v for k, v in state_dict.items() if isinstance(v, torch.Tensor)}
            missing, unexpected = self.pretrained_actor_model.load_state_dict(state_dict, strict=False)
            self.logger.log(
                f'>> Loaded pretrained actor weights from .pth for KL term, '
                f'missing={len(missing)}, unexpected={len(unexpected)}',
                color='green',
            )
        else:
            self.logger.log(f'>> Unsupported pretrained checkpoint format: {pretrained_path}', 'red')
            return

        # keep the reference model fixed for KL regularization
        self.pretrained_actor_model.eval()
        for param in self.pretrained_actor_model.parameters():
            param.requires_grad = False
    
    def _load_plugin_module(self, cfg):
        if getattr(cfg, "plugin", False):
            full_path = Path(cfg.base_dir) / cfg.plugin_dir
            module_path = ".".join(full_path.parts)
            plg_lib = importlib.import_module(module_path)

    def _cleanup_distributed_runtime(self):
        """Best-effort cleanup for transient DDP runtime failures between training rounds."""
        try:
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
                self.logger.log('>> Destroyed stale distributed process group.', 'yellow')
        except Exception as exc:  # pylint: disable=broad-except
            self.logger.log(f'>> Failed to destroy process group cleanly: {exc}', 'yellow')

    def _build_actor_model(self):
        cfg = Config.fromfile(self.config['config_path'])
        # update with fine tuner related override params
        override_params = self.ft_config.get('override_params', {})
        if override_params:
            cfg = override_cfg(cfg, override_params)
        
        # load plugin module if any
        self._load_plugin_module(cfg)

        # build the model
        model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))

        return model

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load_model(self, resume=True):
        load_dir = self._model_dir()
        load_dir.mkdir(exist_ok=True, parents=True)
        episode_files = list(load_dir.glob('*.ckpt'))

        if resume and episode_files:
            self._refresh_checkpoint_pointer_from_disk(reason='resume')
        else:
            if not resume:
                self.logger.log(f">> Clearning all the data in {load_dir}", 'red')
                for file in episode_files:
                    file.unlink()
            self.checkpoint = self.pretrained_model_path
            self.current_iteration = 0

        self._load_pretrained_actor_weights()

    @rank_zero_only
    def update_training_ckpt(self):
        '''
            Update the training checkpoint path to the latest one.
            Also remove older checkpoints to save disk space.
            (Only under rank zero process)
        '''
        load_dir = self._model_dir()
        pattern = re.compile(r"iteration=(\d+)")
        episode_files = sorted(
            load_dir.glob('*.ckpt'),
            key=lambda file: int(pattern.search(file.stem).group(1)),
            reverse=True,
        )
        if episode_files:
            self.checkpoint = episode_files[0].as_posix()
            self.logger.log(f"Updated training checkpoint: {episode_files[0].name}", 'green')
            keep_k = max(2, int(self.config.get('max_version_lag', 1)) + 1)
            for old in episode_files[keep_k:]:
                try:
                    old.unlink()
                except FileNotFoundError:
                    self.logger.log(f"Checkpoint file {old.name} already removed.", 'yellow')
        else:
            self.logger.log('No checkpoint files found.', 'yellow')

    def load_train_checkpoint(self, model):
        if not self.checkpoint:
            self.logger.log('>> Checkpoint path not set. Skipping weight loading.', 'red')
            return

        ckpt_path = Path(self.checkpoint)

        if ckpt_path.suffix == '.ckpt' and not ckpt_path.exists():
            self.logger.log(
                f'>> Checkpoint missing on disk: {ckpt_path}. Trying latest available checkpoint.',
                'yellow',
            )
            recovered = self._refresh_checkpoint_pointer_from_disk(reason='missing checkpoint')
            if not recovered:
                raise FileNotFoundError(f"Checkpoint {ckpt_path} does not exist and no fallback checkpoint found")
            ckpt_path = Path(self.checkpoint)

        if ckpt_path.suffix == '.ckpt':
            ckpt = torch.load(ckpt_path.as_posix(), map_location='cpu')
            state_dict = ckpt.get('state_dict', ckpt)
            model.load_state_dict(state_dict, strict=False)
            # dynamic EMA update for pretrained actor
            self._ema_update_pretrained_actor(model)
            self.logger.log('>> Successfully loaded fine-tuning checkpoint (.ckpt) into training model.', 'green')
        elif ckpt_path.suffix == '.pth':
            # load manually with strict=False: the pretrained .pth predates the
            # plan-mode selection head, which is built eagerly when fine_tuning
            # is on and is meant to keep its init. mmcv's loader also expects a
            # logger exposing ``warning``, which rift.util.logger.Logger lacks.
            ckpt = torch.load(ckpt_path.as_posix(), map_location='cpu')
            state_dict = ckpt.get('state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
            state_dict = {
                re.sub(r'^module\.', '', k): v
                for k, v in state_dict.items()
                if isinstance(v, torch.Tensor)
            }
            missing, unexpected = model.actor.load_state_dict(state_dict, strict=False)
            self.logger.log(
                f'>> Loaded pretrained weights (.pth) into training model, '
                f'missing={len(missing)}, unexpected={len(unexpected)}',
                color='green',
            )
            for key in missing:
                self.logger.log(f'>>   missing key (kept at init): {key}', 'yellow')
            for key in unexpected:
                self.logger.log(f'>>   unexpected key (ignored): {key}', 'yellow')
        else:
            self.logger.log(f'>> Unsupported checkpoint format: {self.checkpoint}', 'red')

    def train(self):
        self.logger.log(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] >> Starting fine-tuning...', color='yellow')

        self.build_train_model()
        dir_path = self._model_dir()

        start_idx = min(self.current_iteration, self.lr_schedule_steps)
        end_idx = min(self.current_iteration + 1, self.lr_schedule_steps)
        # update lr and min_lr
        self.params.lr = self.lr_schedule[start_idx]
        self.params.min_lr = self.lr_schedule[end_idx]

        next_iteration = self.current_iteration + 1

        training_engine: TrainingEngine = build_training_engine(
            cfg=self.cfg,
            dir_path=dir_path,
            iteration=next_iteration,
            torch_module_wrapper=self.train_model,
            buffer=self.buffer,
        )

        fit_succeeded = False
        try:
            self.load_train_checkpoint(model=training_engine.lightning_module.model)
            training_engine.trainer.fit(model=training_engine.lightning_module, datamodule=training_engine.datamodule)
            fit_succeeded = True
        except RuntimeError as exc:
            if 'Broken pipe' in str(exc):
                self.logger.log('>> Detected DDP Broken pipe, cleaning distributed runtime before retry.', 'yellow')
                self._cleanup_distributed_runtime()
            raise
        finally:
            if wandb.run is not None:
                wandb.finish()

            del training_engine
            gc.collect()
            torch.cuda.empty_cache()

        if not fit_succeeded:
            return

        # Only advance the public training iteration after a successful fit.
        self.current_iteration = next_iteration
        self.update_training_ckpt()
        self.buffer.reset_buffer()
        self.logger.log(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] >> Finishing fine-tuning...', color='yellow')
