#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : ppo_pluto.py
@Date    : 2025/01/27
'''
import hydra
import hydra._internal.instantiate._instantiate2

from torch import nn
import torch

from rift.ego.fine_tuner.base_finetuner import FineTuner
from rift.ego.fine_tuner.registry import register_fine_tuner

# Instantiation related symbols
instantiate = hydra._internal.instantiate._instantiate2.instantiate


class CraftContainer(nn.Module):
    """
    Wrap an existing actor model (from E2E_Agent.self.model) with a critic
    for Craft training. This module is used ONLY by the trainer; the fine-tuner
    will not perform inference with it.
    """
    def __init__(self, actor: nn.Module, pretrained_actor: nn.Module = None):
        super().__init__()
        self.actor = actor
        self.pretrained_actor = pretrained_actor

    def train(self, mode: bool = True):
        super().train(mode)
        if self.pretrained_actor is not None:
            self.pretrained_actor.eval()
        return self

    def forward(self, cur_feature):
        """
        Forward only consider the actor output
        """
        actor_output = self.actor(**cur_feature)
        return actor_output
    
    def forward_pretrained(self, cur_feature):
        """
        Forward only consider the pretrained actor output
        """
        if self.pretrained_actor is None:
            raise ValueError("Pretrained actor is not provided.")

        with torch.no_grad():
            actor_output = self.pretrained_actor(**cur_feature)

        return actor_output


@register_fine_tuner("craft")
class CraftFineTuner(FineTuner):
    name = 'craft_finetuner'

    def __init__(self, config, ft_config, logger, extra_hydra_overrides=None):
        super().__init__(config, ft_config, logger, extra_hydra_overrides)
    
    def build_train_model(self):
        # build the Craft container
        self.train_model = CraftContainer(
            actor=self.actor_model,
            pretrained_actor=self.pretrained_actor_model,
        )
        # set train mode
        self.train_model.train()
