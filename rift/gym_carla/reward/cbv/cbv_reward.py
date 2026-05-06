#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : cbv_reward.py
@Date    : 2024/10/13
'''
import numpy as np
from rift.cbv.planning.route_planner.goal_planner import CBVGoalPlanner
from rift.cbv.planning.route_planner.route_planner import CBVRoutePlanner
from rift.gym_carla.reward.cbv import CBV_REWARD_MODELS
from rift.scenario.carla_data_provider import CarlaDataProvider


class CBVBaseReward():
    type = 'base'
    def __init__(self, CBV_route_planner, desired_speed, out_lane_thres):
        self.ego_vehicle = None
        self.CBV_route_planner = CBV_route_planner
        self.desired_speed = desired_speed
        self.out_lane_thres = out_lane_thres

    def set_ego_vehicle(self, ego_vehicle):
        self.ego_vehicle = ego_vehicle

    def get_reward(self, CBVs_collision):
        return {}


class CBVFullTrainReward():
    type = 'FullTrain'
    """
    Reward model for RL model full training.
    """
    def __init__(self, CBV_route_planner, desired_speed, out_lane_thres):
        self.ego_vehicle = None
        self.desired_speed = desired_speed
        self.out_lane_thres = out_lane_thres
        self.CBV_route_planner: CBVGoalPlanner = CBV_route_planner

    def set_ego_vehicle(self, ego_vehicle):
        self.ego_vehicle = ego_vehicle

    def get_reward(self, CBVs_collision):
        """
        Get the CBV step reward
        """
        CBVs_reward = {}
        for CBV_id, CBV in CarlaDataProvider.get_CBVs_by_ego(self.ego_vehicle.id).items():

            # CBV collision punish collide with another vehicle
            # r_collision = -1 if CBVs_collision[CBV_id] is not None else 0
            r_collision = -1 if CBVs_collision[CBV_id] is not None and CBVs_collision[CBV_id]['other_actor_id'] != self.ego_vehicle.id else 0

            # encourage CBV to get closer to the goal point
            delta_dis = self.get_CBV_ego_reward(CBV)  # [-1, 1]

            # terminal reward (reach the goal)
            if CBV_id in CarlaDataProvider.get_CBVs_reach_goal_by_ego(self.ego_vehicle.id).keys():
                terminal_reward = 1
            else:
                terminal_reward = 0

            CBVs_reward[CBV_id] = delta_dis + 15 * r_collision + 15 * terminal_reward
            
        return CBVs_reward
    

    def get_CBV_ego_reward(self, CBV):
        """
            distance ratio and delta distance calculation
        """
        # get the dis between the goal and the CBV
        CBV_loc = CarlaDataProvider.get_location(CBV)
        goal_waypoint = self.CBV_route_planner.get_goal_waypoint()
        dis = CBV_loc.distance(goal_waypoint.transform.location)

        # delta_dis > 0 means ego and CBV are getting closer, otherwise punish CBV drive away from ego
        delta_dis = np.clip(self.CBV_route_planner.get_previous_goal_CBV_dis(CBV.id) - dis, a_min=-1., a_max=1.)
        return delta_dis


class CBVFineTuneReward():
    type = 'FineTune'
    """
    Reward model for pluto fine-tuning.
    """
    def __init__(self, CBV_route_planner, config):
        self.ego_vehicle = None
        self.config = config

        # set the route planner
        self.CBV_route_planner: CBVRoutePlanner = CBV_route_planner
        # get the reward model from the config file
        self.reward_model = CBV_REWARD_MODELS[self.config['reward_model']](self.CBV_route_planner)

    def set_ego_vehicle(self, ego_vehicle):
        self.ego_vehicle = ego_vehicle

    def get_reward(self, CBVs_collision):
        CBVs_reward = {}
        for CBV_id, CBV in CarlaDataProvider.get_CBVs_by_ego(self.ego_vehicle.id).items():

            # get the cooresponding reward for the CBV
            CBVs_reward[CBV_id] = self.reward_model.get_reward(CBV, CBVs_collision[CBV_id])

        return CBVs_reward