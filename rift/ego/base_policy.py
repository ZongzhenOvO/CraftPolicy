#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : base_policy.py
@Date    : 2023/10/4
"""


from typing import Dict
from rift.ego.route_planner.route_planner import EgoRoutePlanner


class EgoBasePolicy:
    name = 'base'
    type = 'unlearnable'

    def __init__(self, config, logger):
        self.ego_vehicles = []
        self.planner_list = []
        self.route_planners: Dict[str, EgoRoutePlanner] = {}
        self.config = config

    def add_ego_and_route(self, ego_vehicle, info, scenario_config):
        self.ego_vehicles.append(ego_vehicle)
    
    def set_buffer(self, buffer, total_routes):
        self.buffer = buffer
        self.total_routes = total_routes

    def set_route_planner(self, route_planner, env_id):
        self.route_planners[env_id] = route_planner

    def train(self, e_i):
        raise NotImplementedError()

    def set_mode(self, mode):
        self.mode = mode

    def get_action(self, state, infos, deterministic):
        raise NotImplementedError()

    def get_render_data(self, env_id):
        return None

    def log_episode_reward(self, episode_reward, episode):
        pass

    def load_model(self, resume=True):
        pass

    def save_model(self, episode):
        pass

    def refresh_latest_checkpoint(self):
        pass

    def get_policy_version(self):
        return 0

    def refresh_checkpoint_by_iteration(self, iteration: int):
        self.refresh_latest_checkpoint()

    def clean_up(self):
        self.ego_vehicles  = []
        self.planner_list = []

    def finish(self):
        pass
