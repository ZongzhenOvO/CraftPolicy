import logging
from typing import Dict, List, Union

import lightning as L
from omegaconf import DictConfig
import torch
import torch.nn as nn
import torch.nn.functional as F
from nuplan_plugin.modeling.types import (
    TargetsType,
)
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from rift.ego.fine_tuner.optim.warmup_cos_lr import WarmupCosLR
from rift.ego.fine_tuner.utils import parse_trainable_rules

logger = logging.getLogger(__name__)


class LightningTrainer(L.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        params: DictConfig,
        trainable_layers: List[str],
        objective_aggregate_mode: str = "mean",
    ) -> None:
        """
        Initializes the class.

        :param model: pytorch model
        :param objectives: list of learning objectives used for supervision at each step
        :param metrics: list of planning metrics computed at each step
        :param batch_size: batch_size taken from dataloader config
        :param optimizer: config for instantiating optimizer. Can be 'None' for older models.
        :param lr_scheduler: config for instantiating lr_scheduler. Can be 'None' for older models and when an lr_scheduler is not being used.
        :param warm_up_lr_scheduler: config for instantiating warm up lr scheduler. Can be 'None' for older models and when a warm up lr_scheduler is not being used.
        :param objective_aggregate_mode: how should different objectives be combined, can be 'sum', 'mean', and 'max'.
        """
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        # Model
        self.model = model
        # Training parameters
        self.lr = params.lr
        self.min_lr = params.min_lr
        self.weight_decay = params.weight_decay
        self.epochs = params.epochs
        self.warmup_epochs = params.warmup_epochs
        self.frame_rate = params.frame_rate
        self.dt = 1.0 / self.frame_rate
        self.objective_aggregate_mode = objective_aggregate_mode
        self.trainable_layers = trainable_layers
        self.use_kl_term = params.use_kl_term
        self.T = params.temperature
        self.policy_weight = params.grpo.policy_weight
        self.distill_weight = params.grpo.distill_weight
        self.kl_loss_weight = params.grpo.kl_loss_weight
        
        self.freeze_parameters(trainable_layers)

    def freeze_parameters(self, trainable_layers=[]):
        # freeze all param
        for param in self.model.parameters():
            param.requires_grad = False

        # unfreeze specific layer
        patterns = parse_trainable_rules(trainable_layers)
        for name, param in self.model.named_parameters():
            if any(name.startswith(pfx) and (not sub or sub in name) for pfx, sub in patterns):
                param.requires_grad = True

    def on_train_start(self) -> None:
        """Freeze the pretrained backbone's BatchNorm running statistics.

        Lightning's ``convert_sync_batchnorm`` (DDP + ``sync_batchnorm=True``)
        runs during ``Trainer.setup``, *after* this module is built, and replaces
        the BatchNorm layers with fresh ``SyncBatchNorm`` modules in train mode.
        Setting them back to eval here (a hook that fires after setup) prevents
        the frozen backbone's running_mean/var from drifting during training.
        """
        from torch.nn.modules.batchnorm import _BatchNorm
        targets = [self.model.actor]
        pretrained = getattr(self.model, "pretrained_actor", None)
        if pretrained is not None:
            targets.append(pretrained)
        for sub in targets:
            for m in sub.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()

    def _step(
        self, batch: Dict, prefix: str
    ) -> torch.Tensor:
        """
        Propagates the model forward and backwards and computes/logs losses and metrics.

        This is called either during training, validation or testing stage.

        :param batch: input batch consisting of features and targets
        :param prefix: prefix prepended at each artifact's name during logging
        :return: model's scalar loss
        """
        # current input output pair
        cur_feature = batch['ego_batch_cur_feature']
        cur_res = self.forward(cur_feature)
        pre_res = self.forward_pretrained(cur_feature)

        loss, stats = self.get_grpo_loss(cur_res, pre_res, batch)

        self._log_step(stats, prefix)

        return loss if self.training else 0.0

    def get_grpo_loss(self, cur_res, pre_res, batch):
        # extract the batch data
        group_advantage = batch['ego_batch_group_advantage']        # (bs, G)
        valid_mask = batch['ego_batch_group_valid_mask']            # (bs, G)

        # the logits of the current actor
        logits = torch.stack([res["planning_logits"] for res in cur_res], dim=0)  # (bs, G)
        
        # mask invalid modes for both behavior and current policy logits
        neg_inf = logits.new_full((), -1e9)
        masked_logits = logits.masked_fill(~valid_mask, neg_inf)

        # scale the logits temperature based on regret
        log_action_probs = F.log_softmax(masked_logits / self.T, dim=1)  # (bs, G)
        action_probs = torch.exp(log_action_probs)  # (bs, G)

        # compute the group-relative reinforce loss using scaled probs
        expected_adv = torch.sum(action_probs * group_advantage, dim=1).mean()
        policy_term = - expected_adv
        
        # entropy (not in loss computation graph)
        entropy = -torch.sum(action_probs * log_action_probs, dim=1).mean().detach()
        
        # reverse KL: KL(student || teacher), always used as distillation loss
        teacher_logits = torch.stack([res["planning_logits"] for res in pre_res], dim=0)
        masked_teacher = teacher_logits.masked_fill(~valid_mask, neg_inf)
        teacher_log_probs = F.log_softmax(masked_teacher / self.T, dim=1).detach()
        teacher_probs = torch.exp(teacher_log_probs)
        distill_term = F.kl_div(teacher_log_probs, action_probs, reduction="batchmean")

        # forward KL: KL(teacher || student), optional update constraint
        if self.use_kl_term:
            kl_term = F.kl_div(log_action_probs, teacher_probs, reduction="batchmean")
        else:
            kl_term = logits.new_zeros(())

        # total loss
        loss_policy = self.policy_weight * policy_term
        loss_distill = self.distill_weight * distill_term
        loss_kl = self.kl_loss_weight * kl_term
        loss = loss_policy + loss_distill + loss_kl

        with torch.no_grad():
            max_probs = action_probs.max(dim=1).values.mean().item()
            stats = {
                "loss": loss.item(),
                "loss_policy": loss_policy.item(),
                "loss_distill": loss_distill.item(),
                "loss_kl": loss_kl.item(),
                "expected_advantage": expected_adv.item(),
                "max_prob": max_probs,
                "entropy": entropy.item(),
                "group_mean": group_advantage.mean().item(),
                "group_std": group_advantage.std().item(),
            }
        
        return loss, stats

    def _log_step(
        self,
        stats: Dict[str, float],
        prefix: str,
    ) -> None:
        """
        Logs the artifacts from a training/validation/test step.

        :param stats: dictionary of artifacts to log
        :param prefix: prefix prepended at each artifact's name
        """

        for key, value in stats.items():
            log_class = "loss" if key == "loss" or key.startswith("loss_") else "objective"
            self.log(
                f"{log_class}/{prefix}_{key}",
                value,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                prog_bar=True if prefix == "train" and key == "loss" else False,
            )

    def training_step(
        self, batch: Dict, batch_idx: int
    ) -> torch.Tensor:
        """
        Step called for each batch example during training.

        :param batch: example batch
        :param batch_idx: batch's index (unused)
        :return: model's loss tensor
        """
        return self._step(batch, "train")

    def validation_step(
        self, batch: Dict, batch_idx: int
    ) -> torch.Tensor:
        """
        Step called for each batch example during validation.

        :param batch: example batch
        :param batch_idx: batch's index (unused)
        :return: model's loss tensor
        """
        return self._step(batch, "val")

    def test_step(
        self, batch: Dict, batch_idx: int
    ) -> torch.Tensor:
        """
        Step called for each batch example during testing.

        :param batch: example batch
        :param batch_idx: batch's index (unused)
        :return: model's loss tensor
        """
        return self._step(batch, "test")

    def forward(self, cur_feature) -> TargetsType:
        """
        Propagates a batch of features through the model.

        :param data: features batch
        :return: model's predictions
        """
        return self.model(cur_feature)

    def forward_pretrained(self, cur_feature) -> TargetsType:
        """Forward through the frozen pretrained actor for KL regularization."""
        return self.model.forward_pretrained(cur_feature)

    def configure_optimizers(
        self,
    ) -> Union[Optimizer, Dict[str, Union[Optimizer, _LRScheduler]]]:
        """
        Configures the optimizers and learning schedules for the training.

        :return: optimizer or dictionary of optimizers and schedules
        """
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (
            nn.Linear,
            nn.Conv1d,
            nn.Conv2d,
            nn.Conv3d,
            nn.MultiheadAttention,
            nn.LSTM,
            nn.GRU,
        )
        blacklist_weight_modules = (
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
            nn.SyncBatchNorm,
            nn.LayerNorm,
            nn.Embedding,
        )
        for module_name, module in self.named_modules():
            for param_name, param in module.named_parameters():
                full_param_name = (
                    "%s.%s" % (module_name, param_name) if module_name else param_name
                )
                
                # only contain the trainable param
                if not param.requires_grad:
                    continue

                if "bias" in param_name:
                    no_decay.add(full_param_name)
                elif "weight" in param_name:
                    if isinstance(module, whitelist_weight_modules):
                        decay.add(full_param_name)
                    elif isinstance(module, blacklist_weight_modules):
                        no_decay.add(full_param_name)
                elif not ("weight" in param_name or "bias" in param_name):
                    no_decay.add(full_param_name)
        
        # only contain the param requires grad
        param_dict = {param_name: param for param_name, param in self.named_parameters() if param.requires_grad}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0
        assert len(param_dict.keys() - union_params) == 0

        optim_groups = [
            {
                "params": [
                    param_dict[param_name] for param_name in sorted(list(decay))
                ],
                "weight_decay": self.weight_decay,
            },
            {
                "params": [
                    param_dict[param_name] for param_name in sorted(list(no_decay))
                ],
                "weight_decay": 0.0,
            },
        ]

        # Get optimizer
        optimizer = torch.optim.AdamW(
            optim_groups, lr=self.lr, weight_decay=self.weight_decay
        )

        # Get lr_scheduler
        scheduler = WarmupCosLR(
            optimizer=optimizer,
            lr=self.lr,
            min_lr=self.min_lr,
            epochs=self.epochs,
            warmup_epochs=self.warmup_epochs,
        )

        return [optimizer], [scheduler]
