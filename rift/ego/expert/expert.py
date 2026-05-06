#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : expert.py
@Date    : 2023/10/22
"""
from typing import Dict, List

import numpy as np

from rift.ego.base_policy import EgoBasePolicy
from rift.ego.expert.autopilot import AutoPilot


class Expert(EgoBasePolicy):
    name = 'expert'
    type = 'unlearnable'

    def __init__(self, config, logger):
        super().__init__(config, logger)
        self.config = config
        self.logger = logger
        self.ego_vehicles = []
        self.planner_list: List[AutoPilot] = []

    def add_ego_and_route(self, ego_vehicle, info, scenario_config):
        # add ego vehicle
        self.ego_vehicles.append(ego_vehicle)

        gps_route = info['gps_route']  # the gps route
        route = info['route']  # the world coord route
        # set route for planner
        planner = AutoPilot(self.config, self.logger)  # initialize the planner
        planner.set_planner(ego_vehicle, gps_route, route)
        self.planner_list.append(planner)

    def get_action(self, obs, infos, deterministic=False) -> Dict[str, np.ndarray]:
        actions = {}
        for i, info in enumerate(infos):
            # select the controller that matches the env_id
            control = self.planner_list[info['env_id']].run_step(obs[i])
            throttle = control.throttle
            steer = control.steer
            brake = control.brake
            actions[info['env_id']] = [throttle, steer, brake]
        data = {
            'ego_action': actions
        }
        return data