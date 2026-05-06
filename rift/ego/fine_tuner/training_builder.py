from dataclasses import dataclass
from pathlib import Path
from typing import cast

from lightning import LightningDataModule, LightningModule, Trainer
from hydra.utils import instantiate

from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    RichProgressBar,
    EarlyStopping,
    Callback,
)
from lightning.pytorch.loggers.wandb import WandbLogger

from rift.ego.fine_tuner.ppo.ppo_datamodule import PPODataModule
from rift.ego.fine_tuner.craft.craft_datamodule import CraftDataModule
from rift.ego.fine_tuner.rift.rift_datamodule import RIFTDataModule
from rift.ego.fine_tuner.grpo.grpo_datamodule import GRPODataModule
from rift.ego.fine_tuner.reinforce_plus.reinforce_plus_datamodule import ReinforcePlusDataModule
from rift.ego.fine_tuner.soft_align.soft_align_datamodule import SoftAlignDataModule
from rift.ego.fine_tuner.callbacks import BufferPreprocessCallback
from rift.gym_carla.buffer.ego_rollout_buffer import EgoRolloutBuffer
from nuplan_plugin.modeling.torch_module_wrapper import TorchModuleWrapper


@dataclass(frozen=True)
class TrainingEngine:
    """Lightning Module engine dataclass wrapping the lightning trainer, lightning_module, and logger."""

    trainer: Trainer  # Module describing NN model, loss, metrics, visualization
    lightning_module: LightningModule  # Module describing NN model, loss, metrics, visualization
    datamodule: LightningDataModule  # Loading data
    training_logger: WandbLogger  # Loading data

    def __repr__(self) -> str:
        """
        :return: String representation of class without expanding the fields.
        """
        return f"<{type(self).__module__}.{type(self).__qualname__} object at {hex(id(self))}>"


def build_lightning_datamodule(
    cfg: DictConfig, buffer: EgoRolloutBuffer
) -> LightningDataModule:
    """
    Build the lightning datamodule from the config.
    :param cfg: Omegaconf dictionary.
    :param buffer: Rollout Buffer for the Ego.
    :return: Instantiated datamodule object.
    """
    DataModule_cfg = cfg.datamodule

    if DataModule_cfg.type == 'ego-ppo':
        data_module = PPODataModule(DataModule_cfg, buffer)
    elif DataModule_cfg.type == 'ego-reinforce-plus':
        data_module = ReinforcePlusDataModule(DataModule_cfg, buffer)
    elif DataModule_cfg.type == 'ego-craft':
        data_module = CraftDataModule(DataModule_cfg, buffer)
    elif DataModule_cfg.type == 'ego-rift':
        data_module = RIFTDataModule(DataModule_cfg, buffer)
    elif DataModule_cfg.type == 'ego-grpo':
        data_module = GRPODataModule(DataModule_cfg, buffer)
    elif DataModule_cfg.type == 'ego-soft_align':
        data_module = SoftAlignDataModule(DataModule_cfg, buffer)
    else:
        raise ValueError(f"DataModule type {DataModule_cfg.type} not supported.")

    return data_module


def build_lightning_module(
    cfg: DictConfig, torch_module_wrapper: TorchModuleWrapper
) -> LightningModule:
    """
    Builds the lightning module from the config.
    :param cfg: omegaconf dictionary
    :param torch_module_wrapper: NN model used for training
    :return: built object.
    """
    # Create the complete Module
    model = instantiate(
        cfg.custom_trainer,
        model=torch_module_wrapper,
    )

    return cast(LightningModule, model)


def build_training_logger(cfg: DictConfig, iteration: int) -> WandbLogger:
    """
    Builds the wandb logger from the config.
    """
    cur_name = f'iteration={iteration}'
    save_dir = Path(cfg.wandb.dir) / cur_name
    save_dir.mkdir(exist_ok=True, parents=True)

    # save the training config
    config_path = save_dir / 'config.yaml'
    OmegaConf.save(cfg, config_path)

    training_logger = WandbLogger(
        save_dir=save_dir,
        project=cfg.wandb.project,
        group=cfg.wandb.group,
        name=cur_name,
        mode=cfg.wandb.mode,
        log_model=cfg.wandb.log_model,
        resume=cfg.wandb.resume,
    )
    return training_logger


def build_custom_trainer(cfg: DictConfig, dir_path: Path, training_logger: WandbLogger,  iteration:int) -> Trainer:
    """
    Builds the lightning trainer from the config.
    :param cfg: omegaconf dictionary
    :param dir_path: path to save the model
    :return: built object.
    """
    params = cfg.lightning.trainer.params

    callbacks = [
        ModelCheckpoint(
            dirpath=dir_path,
            filename=f"iteration={iteration}-epoch={{epoch}}-train_loss={{loss/train_loss:.3f}}",
            auto_insert_metric_name=False,
            monitor=cfg.lightning.trainer.checkpoint.monitor,
            mode=cfg.lightning.trainer.checkpoint.mode,
            save_weights_only=True,
            save_top_k=1,  # save the last checkpoint
            save_last=False,
            enable_version_counter=False,
            every_n_epochs=cfg.lightning.trainer.params.max_epochs,
        ),
        # EarlyStopping(
        #     monitor=cfg.lightning.trainer.early_stopping.monitor,
        #     patience=cfg.lightning.trainer.early_stopping.patience,
        #     mode=cfg.lightning.trainer.early_stopping.mode,
        # ),
        # RichModelSummary(max_depth=1),  # for debugging
        RichProgressBar(),
        LearningRateMonitor(logging_interval="epoch"),
        BufferPreprocessCallback(),
    ]
    
    trainer = Trainer(
        callbacks=callbacks,
        logger=training_logger,
        **params,
    )

    return trainer


def build_training_engine(
    cfg: DictConfig,
    dir_path: Path,
    iteration: int,
    torch_module_wrapper: TorchModuleWrapper,
    buffer: EgoRolloutBuffer,
) -> TrainingEngine:
    """
    Build the core lightning modules: Trainer
    :param cfg: omegaconf dictionary
    :param dir_path: path to save the model
    :param iteration: int
    :param torch_module_wrapper: TorchModuleWrapper
    :param buffer: EgoRolloutBuffer
    :return: TrainingEngine
    """
    # logger
    training_logger = build_training_logger(cfg, iteration)
    # datamodule
    datamodule = build_lightning_datamodule(cfg, buffer)
    # Lightning Trainer
    trainer = build_custom_trainer(cfg, dir_path, training_logger, iteration)
    # Model
    lightning_module = build_lightning_module(cfg, torch_module_wrapper)

    engine = TrainingEngine(trainer=trainer, lightning_module=lightning_module, datamodule=datamodule, training_logger=training_logger)

    return engine
