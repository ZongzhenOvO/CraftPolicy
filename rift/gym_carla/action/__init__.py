#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : __init__.py.py
@Date    : 2024/09/24
"""
from rift.util.lazy_registry import LazyClassRegistry

ACTION_TYPE = LazyClassRegistry({
    'ego_action': 'rift.gym_carla.action.ego_action.EgoAction',
    'cbv_action': 'rift.gym_carla.action.cbv_action.CBVAction',
})