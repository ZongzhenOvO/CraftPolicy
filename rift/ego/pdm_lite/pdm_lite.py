#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : pdm_lite.py
@Date    : 2025/01/14
'''
from typing import Dict, List

import numpy as np

from rift.ego.base_policy import EgoBasePolicy
from rift.ego.pdm_lite.autopilot import AutoPilot


class PDM_LITE(EgoBasePolicy):
    name = 'pdm_lite'
    type = 'unlearnable'

    def __init__(self, config, logger):
        super().__init__(config, logger)
        self.config = config
        self.frame_rate = config['frame_rate']
        self.logger = logger
        self.ego_vehicles = []
        self.planner_list: List[AutoPilot] = []

    def add_ego_and_route(self, ego_vehicle, info, scenario_config):
        # add ego vehicle
        self.ego_vehicles.append(ego_vehicle)

        gps_route = info['gps_route']  # the gps route
        route = info['route']  # the world coord route
        # set route for planner
        planner = AutoPilot(self.frame_rate)  # PDM-LITE don't use target speed but set it by speed limit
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
