#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : __init__.py
@Date    : 2025/12/09
'''
from rift.util.lazy_registry import LazyClassRegistry


SCENARIO_MANAGER_REGISTRY = LazyClassRegistry({
    'scenario': 'rift.scenario.scenario_manager.predefined_scenario.scenario_manager.ScenarioManagerDef',
    'rule': 'rift.scenario.scenario_manager.generative_scenario.scenario_manager.ScenarioManagerGen',
    'il': 'rift.scenario.scenario_manager.generative_scenario.scenario_manager.ScenarioManagerGen',
    'rl': 'rift.scenario.scenario_manager.generative_scenario.scenario_manager.ScenarioManagerGen',
})

ROUTE_SCENARIO_REGISTRY = LazyClassRegistry({
    'scenario': 'rift.scenario.scenario_manager.predefined_scenario.route_scenario.RouteScenarioDef',
    'rule': 'rift.scenario.scenario_manager.generative_scenario.route_scenario.RouteScenarioGen',
    'il': 'rift.scenario.scenario_manager.generative_scenario.route_scenario.RouteScenarioGen',
    'rl': 'rift.scenario.scenario_manager.generative_scenario.route_scenario.RouteScenarioGen',
})