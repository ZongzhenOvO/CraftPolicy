#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : __init__.py
@Date    : 2023/10/4
"""
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from rift.util.lazy_registry import LazyClassRegistry


EGO_POLICY_LIST = LazyClassRegistry({
    'behavior': 'rift.ego.behavior.Behavior',
    'ppo': 'rift.ego.rl.ppo.PPO',
    'expert': 'rift.ego.expert.expert.Expert',
    'plant_v2': 'rift.ego.plant_v2.plant_v2.PlanTV2',
    'pdm_lite': 'rift.ego.pdm_lite.pdm_lite.PDM_LITE',
    'vad': 'rift.ego.b2d.e2e_agent.VAD',
    'uniad': 'rift.ego.b2d.e2e_agent.UniAD',
    'sparsedrive': 'rift.ego.b2d.e2e_agent.SparseDrive',
    'sparsedrive_scorer': 'rift.ego.b2d.e2e_agent.SparseDrive',
    'hip_ad': 'rift.ego.b2d.e2e_agent.HiPAD',
    'mind_drive': 'rift.ego.b2d.e2e_agent.MindDrive'
})
