#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : __init__.py
@Date    : 2024/8/15
"""
from rift.util.lazy_registry import LazyClassRegistry


CBV_POLICY_LIST = LazyClassRegistry({
    'autopilot': 'rift.cbv.planning.dummy_policy.DummyPolicy',  # placeholder for autopilot background vehicles
    'scenario': 'rift.cbv.planning.dummy_policy.DummyPolicy',   # placeholder for scenario actors
    'ppo': 'rift.cbv.planning.rl.ppo.PPO',
    'frea': 'rift.cbv.planning.rl.frea.FREA',
    'fppo_rs': 'rift.cbv.planning.rl.frea.FPPORs',
    'pluto': 'rift.cbv.planning.pluto.pluto.PLUTO',
    'sft_pluto': 'rift.cbv.planning.fine_tuner.sft.sft_pluto.SFTPluto',
    'rtr_pluto': 'rift.cbv.planning.fine_tuner.sft.rtr_pluto.rtr_pluto.RTRPluto',
    'rs_pluto': 'rift.cbv.planning.fine_tuner.sft.rs_pluto.rs_pluto.RewardShapingPluto',
    'reinforce_pluto': 'rift.cbv.planning.fine_tuner.rlft.reinforce_pluto.reinforce_pluto.ReinforcePluto',
    'ppo_pluto': 'rift.cbv.planning.fine_tuner.rlft.ppo_pluto.ppo_pluto.PPOPluto',
    'grpo_pluto': 'rift.cbv.planning.fine_tuner.rlft.grpo_pluto.grpo_pluto.GRPOPluto',
    'rift_pluto': 'rift.cbv.planning.fine_tuner.rlft.rift_pluto.rift_pluto.RIFTPluto',
    'forsim_pluto': 'rift.cbv.planning.fine_tuner.rlft.rift_pluto.rift_pluto.RIFTPluto',
})
