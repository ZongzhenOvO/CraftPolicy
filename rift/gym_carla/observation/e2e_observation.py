#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : e2e_observation.py
@Date    : 2025/10/08
'''

import copy

from rift.ego.b2d.e2e_agent import E2E_Agent
from rift.ego.b2d.utils.agent_wrapper import AgentWrapper
from rift.gym_carla.observation.base_observation import EgoBaseObservation
from rift.gym_carla.reward.ego.ego_reward import EgoFineTuneReward


class EgoE2EObservation(EgoBaseObservation):
    type = 'ego_e2e_obs'

    def __init__(self, env_params, ego_policy: E2E_Agent, scenario_manager):
        super().__init__(env_params, ego_policy, scenario_manager)
        self.ego_policy = ego_policy

        # load the config for e2e model
        self.config = self.ego_policy.config
        self.ego_reward = EgoFineTuneReward(self.ego_route_planner, self.config)

    def get_obs(self, ego_vehicle, env_id):
        """
        get the observation
        """
        wrapper_planner: AgentWrapper = self.ego_policy.planner_list[env_id]
        # e2e planner inference
        wrapper_planner()
        # get the observation from the planner
        obs = wrapper_planner.get_obs()

        # add ego status
        obs['ego_status'] = copy.deepcopy(self.scenario_manager.ego_status)
        
        return obs
    
    def get_tran_obs(self, ego_vehicle, next_obs):
        # ego vehicle share same next observation and transition observation
        return copy.deepcopy(next_obs)