#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : __init__.py
@Date    : 2025/07/07
'''

from rift.ego.forward_simulation.other_agents_rollout.constant_rollout import ConstantPropagateRollout
from rift.ego.forward_simulation.other_agents_rollout.decay_rollout import DecayPropagateRollout


# others rollout paradigms for "perfect tracking" or "trajectory tracking" forward simulation
OTHERS_CONSTANT_ROLLOUT_PARADIGMS = {
    'constant': ConstantPropagateRollout,
    'decay': DecayPropagateRollout,
}
