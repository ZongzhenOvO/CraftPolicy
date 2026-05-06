#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : __init__.py
@Date    : 2025/06/04
'''
from rift.util.lazy_registry import LazyClassRegistry


FORWARD_SIMULATION_PARADIGMS = LazyClassRegistry({
    'trajectory_tracker': 'rift.ego.forward_simulation.paradigms.trajectory_tracker.TrajectoryTracker',
    'perfect_tracker': 'rift.ego.forward_simulation.paradigms.perfect_tracker.PerfectTracker',
})