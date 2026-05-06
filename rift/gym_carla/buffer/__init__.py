#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : __init__.py.py
@Date    : 2024/09/21
"""
from rift.util.lazy_registry import LazyClassRegistry


BUFFER_LIST = LazyClassRegistry({
    'ego_rollout': 'rift.gym_carla.buffer.ego_rollout_buffer.EgoRolloutBuffer',
    'cbv_rollout': 'rift.gym_carla.buffer.cbv_rollout_buffer.CBVRolloutBuffer',
})
