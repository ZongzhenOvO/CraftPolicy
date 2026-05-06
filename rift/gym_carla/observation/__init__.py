#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : __init__.py.py
@Date    : 2024/09/24
"""
from rift.util.lazy_registry import LazyClassRegistry

OBSERVATION_LIST = LazyClassRegistry({
    'ego_no_obs': 'rift.gym_carla.observation.base_observation.EgoBaseObservation',
    'cbv_no_obs': 'rift.gym_carla.observation.base_observation.CBVBaseObservation',
    'ego_simple_obs': 'rift.gym_carla.observation.base_observation.EgoSimpleObservation',
    'ego_normal_obs': 'rift.gym_carla.observation.base_observation.EgoNormalObservation',
    'ego_e2e_obs': 'rift.gym_carla.observation.e2e_observation.EgoE2EObservation',
    'cbv_normal_obs': 'rift.gym_carla.observation.base_observation.CBVNormalObservation',
    'cbv_pluto_obs': 'rift.gym_carla.observation.pluto_observation.CBVPlutoObservation',
    'cbv_sft_pluto_obs': 'rift.gym_carla.observation.ft_pluto_observation.CBVSFTPlutoObservation',
    'cbv_rtr_pluto_obs': 'rift.gym_carla.observation.ft_pluto_observation.CBVRTRPlutoObservation',
    'cbv_rs_pluto_obs': 'rift.gym_carla.observation.ft_pluto_observation.CBVRSPlutoObservation',
    'cbv_reinforce_pluto_obs': 'rift.gym_carla.observation.ft_pluto_observation.CBVReinforcePlutoObservation',
    'cbv_ppo_pluto_obs': 'rift.gym_carla.observation.ft_pluto_observation.CBVPPOPlutoObservation',
    'cbv_grpo_pluto_obs': 'rift.gym_carla.observation.ft_pluto_observation.CBVGRPOPlutoObservation',
    'cbv_rift_pluto_obs': 'rift.gym_carla.observation.ft_pluto_observation.CBVRIFTPlutoObservation',
})
