#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : PlanT.py
@Date    : 2023/10/23
"""
import os
from typing import Dict, List

import numpy as np

from rift.ego.base_policy import EgoBasePolicy
from rift.ego.plant_v2.plant_agent import PlanTAgent

import hydra
import hydra._internal.instantiate._instantiate2
instantiate = hydra._internal.instantiate._instantiate2.instantiate


class PlanTV2(EgoBasePolicy):
    name = 'plant_v2'
    type = 'learnable'

    def __init__(self, config, logger):
        super().__init__(config, logger)
        self.config = config
        self.logger = logger
        self.ego_vehicles = []
        self.planner_list: List[PlanTAgent] = []

        plant_cfg_path = self.config["plant_cfg_path"]
        plant_cfg_name = self.config["plant_cfg_name"]

        # use the updated plant hydra cfg
        hydra.initialize(config_path=plant_cfg_path, version_base=None)
        self.cfg = hydra.compose(config_name=plant_cfg_name)

        self.logger.log(f">> Loading PlanT ego model from {os.path.basename(self.cfg.pretrained_ckpt)}")

    def add_ego_and_route(self, ego_vehicle, info, scenario_config):
        # add ego vehicle
        self.ego_vehicles.append(ego_vehicle)

        gps_route = info['gps_route']  # the gps route
        route = info['route']  # the world coord route
        # set route for planner
        planner = PlanTAgent(self.cfg, self.logger)  # initialize the planner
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
