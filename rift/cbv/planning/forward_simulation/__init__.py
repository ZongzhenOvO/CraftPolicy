#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : __init__.py
@Date    : 2025/06/04
'''
from rift.util.lazy_registry import LazyClassRegistry


FORWARD_SIMULATION_PARADIGMS = LazyClassRegistry({
    'perfect_tracker': 'rift.cbv.planning.forward_simulation.paradigms.perfect_tracker.PerfectTracker',
    'trajectory_tracker': 'rift.cbv.planning.forward_simulation.paradigms.trajectory_tracker.TrajectoryTracker',
    'step_tracker': 'rift.cbv.planning.forward_simulation.paradigms.step_tracker.StepTracker',
    'closest_step_tracker': 'rift.cbv.planning.forward_simulation.paradigms.closest_step_tracker.ClosestStepTracker',
    'mode_step_tracker': 'rift.cbv.planning.forward_simulation.paradigms.mode_step_tracker.ModeStepTracker',
})