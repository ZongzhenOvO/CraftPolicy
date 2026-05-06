#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : __init__.py
@Date    : 2025/06/30
'''

from rift.cbv.planning.trajectory_sampler.greedy_sampler import GreedySampler
from rift.cbv.planning.trajectory_sampler.momentum_sampler import MomentumSampler
from rift.cbv.planning.trajectory_sampler.topk_sampler import TopKSampler


TRAJECTORY_SAMPLERS = {
    'greedy': GreedySampler,
    'momentum': MomentumSampler,
    'topk': TopKSampler,
}