#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : pluto_observation.py
@Date    : 2024/09/25
"""
import copy
import numpy as np
import yaml
from rift.cbv.planning.pluto.feature_builder.pluto_feature_builder import PlutoFeatureBuilder
from rift.gym_carla.observation.base_observation import CBVBaseObservation

from rift.gym_carla.reward.cbv.cbv_reward import CBVFineTuneReward
from rift.scenario.carla_data_provider import CarlaDataProvider
from rift.cbv.planning.route_planner.route_planner import CBVRoutePlanner
from rift.util.torch_util import get_device_name
from nuplan_plugin.actor_state.state_representation import StateSE2

def wp_to_se2(wp):
    tf = wp.transform
    return StateSE2(
        x=tf.location.x,
        y=-tf.location.y,  # from left-hand to right-hand
        heading=-np.deg2rad(tf.rotation.yaw),
    )


class CBVPlutoObservation(CBVBaseObservation):
    type = 'cbv_pluto_obs'

    def __init__(self, env_params, CBV_policy, scenario_manager, config_path='rift/cbv/planning/config/pluto.yaml'):
        super().__init__(env_params, CBV_policy, scenario_manager)

        # load the config for pluto model
        self.config = self.load_config(config_path)
        
        # init the route planner for CBV
        self.CBV_route_planner = CBVRoutePlanner(env_params)
        
        # init the reward function for CBV
        self.CBV_reward = CBVFineTuneReward(self.CBV_route_planner, self.config)
        self.mode = env_params['mode']
        self._render = env_params['need_video_render']
        self.device = get_device_name()

        # init the feature builder for pluto model
        self.feature_builder = PlutoFeatureBuilder(self.config, self.CBV_route_planner, self.mode)

        # init CBV nearby agents dict
        self.CBV_nearby_agents = {}

    def load_config(self, config_path):
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        return config

    def get_obs(self, ego_vehicle, env_id):
        """
            cbv full obs:
        """
        CBVs_obs = {}
        for CBV_id, CBV in CarlaDataProvider.get_CBVs_by_ego(ego_vehicle.id).items():
            # get the nearby agents for each CBV
            self.CBV_nearby_agents[CBV_id] = CarlaDataProvider.get_CBV_nearby_agents(ego_vehicle.id, CBV_id)
            self._get_obs(CBVs_obs, CBV_id, CBV)

        return CBVs_obs

    def _get_obs(self, CBVs_obs, CBV_id, CBV):
        # feature data for pluto model
        features = self.feature_builder.build_feature(CBV, self.CBV_nearby_agents[CBV_id], self.mode)
        
        CBVs_obs[CBV_id] = {
            'raw_pluto_feature': features["PlutoFeature"].to_feature_tensor(),
        }

        # update the render data
        if self._render:
            route_waypoints = [wp_to_se2(wp) for wp, _ in features["route_elements"]]
            interaction_wp = wp_to_se2(features["interaction_wp"])

            CBVs_obs[CBV_id].update({
                'route_waypoints': route_waypoints,
                'interaction_wp': interaction_wp,
                'route_ids': features["route_ids"],
                'reference_lines': features["reference_lines"],
            })

    def get_tran_obs(self, ego_vehicle, next_obs):
        tran_obs = {}
        for CBV_id, CBV in CarlaDataProvider.get_CBVs_by_ego(ego_vehicle.id).items():
            cur_CBV_nearby_agents = CarlaDataProvider.get_CBV_nearby_agents(ego_vehicle.id, CBV_id)
            if CBV_id in next_obs and self.CBV_nearby_agents.get(CBV_id, None) == cur_CBV_nearby_agents:
                # Only isolate reused entries that would otherwise alias the next-step obs.
                tran_obs[CBV_id] = copy.deepcopy(next_obs[CBV_id])
            else:
                self.CBV_nearby_agents[CBV_id] = cur_CBV_nearby_agents
                self._get_obs(tran_obs, CBV_id, CBV)
        # clear the nearby agents dict
        self.CBV_nearby_agents = {}
        return tran_obs
