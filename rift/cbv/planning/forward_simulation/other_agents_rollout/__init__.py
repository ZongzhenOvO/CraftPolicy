#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : __init__.py
@Date    : 2025/07/07
'''

from rift.cbv.planning.forward_simulation.other_agents_rollout.constant_rollout import ConstantPredictRollout, ConstantPropagateRollout
from rift.cbv.planning.forward_simulation.other_agents_rollout.step_by_step_rollout import StepByStepPredictRollout


# others rollout paradigms for "perfect tracking" or "trajectory tracking" forward simulation
OTHERS_CONSTANT_ROLLOUT_PARADIGMS = {
    'prop': ConstantPropagateRollout,
    'pred': ConstantPredictRollout,
}

# others rollout paradigms for "step tracking" or "closest step tracking" forward simulation
OTHERS_STEP_BY_STEP_ROLLOUT_PARADIGMS = {
    'step': StepByStepPredictRollout,
    'prop': ConstantPropagateRollout,
    'pred': ConstantPredictRollout,
}


REQUIRED_PREDICTION_TRAINING = {
    'pred', 'step'
}

PREDICTION_LAYERS = ["agent_predictor.loc_predictor", "agent_predictor.yaw_predictor", "agent_predictor.vel_predictor"]