import torch
import torch.nn as nn
import numpy as np

from mmcv.datasets.dd3d.layers.normalization import Scale
from mmcv.models import Linear, bias_init_with_prob
from mmcv.models.backbones.base_module import Sequential, BaseModule
from mmcv.models.utils import xavier_init
from mmcv.models.bricks.registry import (
    PLUGIN_LAYERS,
)

from ...core.box3d import *
from ..blocks import linear_relu_ln


@PLUGIN_LAYERS.register_module()
class MotionPlanningRefinementModule(BaseModule):
    def __init__(
        self,
        embed_dims=256,
        fut_ts=12,
        fut_mode=6,
        ego_fut_ts=6,
        ego_fut_mode=3,
        num_cmd=3,
    ):
        super(MotionPlanningRefinementModule, self).__init__()
        self.embed_dims = embed_dims
        self.fut_ts = fut_ts
        self.fut_mode = fut_mode
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.num_cmd = num_cmd

        self.motion_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2),
            Linear(embed_dims, 1),
        )
        self.motion_reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, fut_ts * 2),
        )
        self.plan_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2),
            Linear(embed_dims, 1),
        )
        self.plan_reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, ego_fut_ts * 2),
        )
        self.plan_status_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, 10),
        )

    def init_weight(self):
        bias_init = bias_init_with_prob(0.01)
        nn.init.constant_(self.motion_cls_branch[-1].bias, bias_init)
        nn.init.constant_(self.plan_cls_branch[-1].bias, bias_init)

    def forward(
        self,
        motion_query,
        plan_query,
        ego_feature,
        ego_anchor_embed,
    ):
        bs, num_anchor = motion_query.shape[:2]
        motion_cls = self.motion_cls_branch(motion_query).squeeze(-1)
        motion_reg = self.motion_reg_branch(motion_query).reshape(bs, num_anchor, self.fut_mode, self.fut_ts, 2)
        plan_cls = self.plan_cls_branch(plan_query).squeeze(-1)
        plan_reg = self.plan_reg_branch(plan_query).reshape(bs, 1, self.num_cmd * self.ego_fut_mode, self.ego_fut_ts, 2)
        planning_status = self.plan_status_branch(ego_feature + ego_anchor_embed)
        return motion_cls, motion_reg, plan_cls, plan_reg, planning_status


@PLUGIN_LAYERS.register_module()
class MotionPredModule(BaseModule):
    def __init__(
        self,
        embed_dims=256,
        fut_ts=12,
        fut_mode=6,
    ):
        super(MotionPredModule, self).__init__()
        self.embed_dims = embed_dims
        self.fut_ts = fut_ts
        self.fut_mode = fut_mode

        self.motion_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2),
            Linear(embed_dims, 1),
        )
        self.motion_reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, fut_ts * 2),
        )

    def init_weight(self):
        bias_init = bias_init_with_prob(0.01)
        nn.init.constant_(self.motion_cls_branch[-1].bias, bias_init)

    def forward(
        self,
        motion_query,
    ):
        bs, num_anchor = motion_query.shape[:2]
        motion_cls = self.motion_cls_branch(motion_query).squeeze(-1)
        motion_reg = self.motion_reg_branch(motion_query).reshape(bs, num_anchor, self.fut_mode, self.fut_ts, 2)
        return motion_cls, motion_reg


@PLUGIN_LAYERS.register_module()
class TemporalTrajPredModule(BaseModule):
    def __init__(
        self,
        embed_dims=256,
        plan_config=None,
    ):
        super(TemporalTrajPredModule, self).__init__()
        self.embed_dims = embed_dims
        self.plan_config = plan_config
        self.traj_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 2, 2),
            Linear(embed_dims, 1),
        )
        if "gt_col" in self.plan_config:
            self.gt_col_cls_branch = nn.Sequential(
                *linear_relu_ln(embed_dims, 2, 2),
                Linear(embed_dims, 1),
            )
        if "pred_col" in self.plan_config:
            self.pred_col_cls_branch = nn.Sequential(
                *linear_relu_ln(embed_dims, 2, 2),
                Linear(embed_dims, 1),
            )

    def init_weight(self):
        bias_init = bias_init_with_prob(0.02)
        nn.init.constant_(self.traj_cls_branch[-1].bias, bias_init)
        if "gt_col" in self.plan_config:
            nn.init.constant_(self.gt_col_cls_branch[-1].bias, bias_init)
        if "pred_col" in self.plan_config:
            nn.init.constant_(self.pred_col_cls_branch[-1].bias, bias_init)

    def forward(
        self,
        traj_query,
        traj_anchor,
    ):
        output = {}
        traj_cls = self.traj_cls_branch(traj_query)
        output["traj_cls"] = traj_cls
        output["traj_reg"] = traj_anchor

        if "gt_col" in self.plan_config:
            gt_col_cls = self.gt_col_cls_branch(traj_query)
            output["gt_col_cls"] = gt_col_cls

        if "pred_col" in self.plan_config:
            pred_col_cls = self.gt_col_cls_branch(traj_query)
            output["pred_col_cls"] = pred_col_cls
        
        return output