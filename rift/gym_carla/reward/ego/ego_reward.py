#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : ego_reward.py
@Date    : 2024/10/13
'''
import numpy as np

from rift.ego.route_planner.route_planner import EgoRoutePlanner
from rift.gym_carla.reward.ego import EGO_REWARD_MODELS
from rift.gym_carla.utils.misc import get_lane_dis, get_pos
from rift.scenario.carla_data_provider import CarlaDataProvider


class EgoBaseReward():
    def __init__(self, desired_speed, out_lane_thres):
        self.ego_vehicle = None
        self.desired_speed = desired_speed
        self.out_lane_thres = out_lane_thres

    def set_ego_vehicle(self, ego_vehicle):
        self.ego_vehicle = ego_vehicle

    def get_reward(self, local_route_waypoints, ego_status):
        """
        Get the ego step reward
        """
        r_collision = -1 if ego_status['collide'] else 0
        # reward for steering:
        r_steer = -self.ego_vehicle.get_control().steer ** 2

        # reward for out of lane
        ego_x, ego_y = get_pos(self.ego_vehicle)
        dis, w = get_lane_dis(local_route_waypoints, ego_x, ego_y)
        r_out = -1 if abs(dis) > self.out_lane_thres else 0

        # reward for speed tracking
        v = CarlaDataProvider.get_velocity(self.ego_vehicle, as_scalar=False)

        # cost for too fast
        lspeed = np.array([v.x, v.y])
        lspeed_lon = np.dot(lspeed, w)
        r_fast = -1 if lspeed_lon > self.desired_speed else 0

        # cost for lateral acceleration
        r_lat = -abs(self.ego_vehicle.get_control().steer) * lspeed_lon ** 2

        # combine all rewards
        # r = 1 * r_collision + 1 * lspeed_lon + 10 * r_fast + 1 * r_out + r_steer * 5 + 0.2 * r_lat
        # reward from "Interpretable End-to-End Urban Autonomous Driving With Latent Deep Reinforcement Learning"
        r = 10 * r_collision + 1 * lspeed_lon + 10 * r_fast + 1 * r_out + r_steer * 5 + 0.2 * r_lat - 0.1
        return r


class EgoFineTuneReward():
    type = 'FineTune'
    """
    Reward model for E2E fine-tuning.
    """
    def __init__(self, ego_route_planner, config):
        self.ego_vehicle = None
        self.config = config
        # get the reward model name from the config file
        real_reward_model = config.get("fine_tuner", {}).get(
            config.get("ego_fine_tuner", ""), {}
        ).get("real_reward_model", "none")

        # set the route planner
        self.ego_route_planner: EgoRoutePlanner = ego_route_planner
        # get the reward model from the config file
        self.reward_model = EGO_REWARD_MODELS[real_reward_model](self.ego_route_planner)

    def set_ego_vehicle(self, ego_vehicle):
        self.ego_vehicle = ego_vehicle
        self.reward_model.reset()

    def get_reward(self, local_route_waypoints, ego_status):

        # get the cooresponding reward for the ego vehicle
        ego_reward = self.reward_model.get_reward(self.ego_vehicle, ego_status)

        return ego_reward


class EgoMonitorReward:
    """
    A unified monitor-only reward that is always computed with CARL.
    """

    def __init__(self, ego_route_planner):
        self.ego_vehicle = None
        self.reward_model = EGO_REWARD_MODELS['carl'](ego_route_planner)

    def set_ego_vehicle(self, ego_vehicle):
        self.ego_vehicle = ego_vehicle
        self.reward_model.reset()

    def get_reward(self, local_route_waypoints, ego_status):
        return self.reward_model.get_reward(self.ego_vehicle, ego_status)
