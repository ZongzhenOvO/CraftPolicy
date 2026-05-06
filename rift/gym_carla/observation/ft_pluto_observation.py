#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : sft_pluto_observation.py
@Date    : 2024/09/25
"""

from rift.gym_carla.observation.pluto_observation import CBVPlutoObservation, wp_to_se2


class CBVSFTPlutoObservation(CBVPlutoObservation):
    type = 'cbv_sft_pluto_obs'

    def __init__(self, env_params, CBV_policy, scenario_manager, config_path='rift/cbv/planning/config/sft_pluto.yaml'):
        super().__init__(env_params, CBV_policy, scenario_manager, config_path)


class CBVRTRPlutoObservation(CBVPlutoObservation):
    type = 'cbv_rtr_pluto_obs'

    def __init__(self, env_params, CBV_policy, scenario_manager, config_path='rift/cbv/planning/config/rtr_pluto.yaml'):
        super().__init__(env_params, CBV_policy, scenario_manager, config_path)


class CBVRSPlutoObservation(CBVPlutoObservation):
    type = 'cbv_rs_pluto_obs'

    def __init__(self, env_params, CBV_policy, scenario_manager, config_path='rift/cbv/planning/config/rs_pluto.yaml'):
        super().__init__(env_params, CBV_policy, scenario_manager, config_path)


class CBVReinforcePlutoObservation(CBVPlutoObservation):
    type = 'cbv_reinforce_pluto_obs'

    def __init__(self, env_params, CBV_policy, scenario_manager, config_path='rift/cbv/planning/config/reinforce_pluto.yaml'):
        super().__init__(env_params, CBV_policy, scenario_manager, config_path=config_path)


class CBVPPOPlutoObservation(CBVPlutoObservation):
    type = 'cbv_ppo_pluto_obs'

    def __init__(self, env_params, CBV_policy, scenario_manager, config_path='rift/cbv/planning/config/ppo_pluto.yaml'):
        super().__init__(env_params, CBV_policy, scenario_manager, config_path)


class CBVGRPOPlutoObservation(CBVPlutoObservation):
    type = 'cbv_grpo_pluto_obs'

    def __init__(self, env_params, CBV_policy, scenario_manager, config_path='rift/cbv/planning/config/grpo_pluto.yaml'):
        super().__init__(env_params, CBV_policy, scenario_manager, config_path)
    
    def _get_obs(self, CBVs_obs, CBV_id, CBV):
        features = self.feature_builder.build_feature(CBV, self.CBV_nearby_agents[CBV_id], self.mode)
        
        CBVs_obs[CBV_id] = {
            'raw_pluto_feature': features["PlutoFeature"].to_feature_tensor(),
            'route_ids': features["route_ids"],
            'reference_lines': features["reference_lines"],
        }

        # update the render data
        if self._render:
            # from left-hand to right-hand
            route_waypoints = [wp_to_se2(wp) for wp, _ in features["route_elements"]]
            interaction_wp = wp_to_se2(features["interaction_wp"])

            CBVs_obs[CBV_id].update({
                'route_waypoints': route_waypoints,
                'interaction_wp': interaction_wp,  
            })

class CBVRIFTPlutoObservation(CBVGRPOPlutoObservation):
    type = 'cbv_rift_pluto_obs'

    def __init__(self, env_params, CBV_policy, scenario_manager, config_path='rift/cbv/planning/config/rift_pluto.yaml'):
        super().__init__(env_params, CBV_policy, scenario_manager, config_path)