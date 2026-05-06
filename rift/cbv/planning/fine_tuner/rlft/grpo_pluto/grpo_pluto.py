#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : grpo_pluto.py
@Date    : 2025/01/27
'''
import numpy as np
from shapely import Point
import torch

from typing import Any, Dict, List
from rift.cbv.planning.fine_tuner.rlft.rlft_pluto import RLFTPluto
from rift.cbv.planning.forward_simulation.feature_builder.history_feature_builder import HistoryFeatureBuilder
from rift.cbv.planning.forward_simulation.feature_builder.virtual_feature_builder import VirtualPlutoFeatureBuilder
from rift.cbv.planning.pluto.feature_builder.pluto_feature import PlutoFeature
from rift.cbv.planning.pluto.model.pluto_model import PlanningModel
from rift.util.nuplan_map_utils import DRIVABLE_AREA, CarlaMap
from rift.gym_carla.utils.common import get_agents_actions
from rift.scenario.carla_data_provider import CarlaDataProvider
from rift.util.torch_util import CUDA


class GRPOPluto(RLFTPluto):
    name = 'grpo_pluto'
    type = 'rlft'

    def __init__(self, config, logger):
        super().__init__(config, logger)

        # the reference model
        self.ref_model = CUDA(PlanningModel(radius=self.radius, use_prediction=self._use_prediction))
        self.ref_model.load_state_dict(self.load_infer_checkpoint(self._ckpt_path, device_name=self.device))
        self.ref_model.eval()

        self.virtual_feature_builder = VirtualPlutoFeatureBuilder()
        self.virtual_map_radius = self.virtual_feature_builder.map_radius
        self.virtual_max_agent = self.virtual_feature_builder.max_agent
        self.virtual_history_samples = self.virtual_feature_builder.history_samples
        self.history_feature_builder = HistoryFeatureBuilder(history_samples=self.virtual_history_samples)

    def get_action(self, CBVs_obs_list, infos, deterministic=False) -> Dict[str, List[Dict[Any, Any]]]:
        CBVs_action = [{} for _ in range(self.num_scenario)]
        CBVs_old_group_logits = [{} for _ in range(self.num_scenario)]
        CBVs_ref_group_logits = [{} for _ in range(self.num_scenario)]
        CBVs_advantage_infos = [{} for _ in range(self.num_scenario)]

        for info, CBVs_obs in zip(infos, CBVs_obs_list):
            if not CBVs_obs:
                continue
            
            env_id = info['env_id']
            pluto_feature_data = PlutoFeature.collate([CBV_obs['raw_pluto_feature'] for CBV_obs in CBVs_obs.values()]).to_device(self.device).data
            with torch.inference_mode():
                pluto_output = self.pluto_model(pluto_feature_data)
                ref_pluto_output = self.ref_model(pluto_feature_data)
            for index, (CBV_id, CBV_obs) in enumerate(CBVs_obs.items()):
                # get the action for the inference
                (
                    CBVs_action[env_id][CBV_id],
                    CBVs_old_group_logits[env_id][CBV_id],
                    CBVs_ref_group_logits[env_id][CBV_id],
                    CBVs_advantage_infos[env_id][CBV_id]
                ) = self._get_action(pluto_feature_data, pluto_output, ref_pluto_output, CBV_obs, env_id, CBV_id, index)
        
        # render part
        if self._render:
            for info in infos:
                env_id = info['env_id']
                ego = CarlaDataProvider.get_ego_vehicle_by_env_id(env_id)
                ego_state = CarlaDataProvider.get_current_state(ego)
                nearby_agents = CarlaDataProvider.get_ego_nearby_agents(ego.id)
                nearby_agents_states = {agent.id: CarlaDataProvider.get_current_state(agent) for agent in nearby_agents}

                self._render_data[env_id].update({
                    'ego_states': {ego.id: ego_state},
                    'nearby_agents_states': nearby_agents_states
                })
        
        # clean useless CBVs
        self._clean_CBVs(infos, CBVs_obs_list)

        data = {
            'CBVs_actions': CBVs_action,
            'CBVs_actions_old_group_logits': CBVs_old_group_logits,
            'CBVs_actions_ref_group_logits': CBVs_ref_group_logits,
            'CBVs_advantage_infos': CBVs_advantage_infos,
        }

        return data

    def _get_action(self, pluto_feature_data, pluto_output, ref_pluto_output, CBV_obs, env_id, CBV_id, index):
        CBV = CarlaDataProvider.get_actor_by_id(CBV_id)
        CBV_history_states = CarlaDataProvider.get_history_state(CBV)
        CBV_state = CBV_history_states[-1]

        candidate_trajectories = pluto_output["candidate_trajectories"][index]  # tensor [padded_R, M, T, C]
        probability = pluto_output["probability"][index]  # tensor [padded_R, M]
        r_valid_mask = pluto_feature_data["reference_line"]["valid_mask"][index].any(-1)  # [padded_R, ]
        candidate_trajectories = candidate_trajectories[r_valid_mask]  # [Valid_R, M, T, C]
        probability = probability[r_valid_mask]    # [Valid_R, M]

        if self._use_prediction:
            predictions = pluto_output["output_prediction"][index].cpu().numpy()
        else:
            predictions = None

        # force strict alignment with the ego local coordinate system
        candidate_trajectories = self._rebase_trajectories(candidate_trajectories)

        # sample the trajectory based on the learning based score
        sampled_trajectory, sampled_probability, sorted_candidate_trajectories, _ = self.traj_sampler.sample(
            candidate_trajectories=candidate_trajectories,
            logits=probability,
            CBV_state=CBV_state,
            env_id=env_id
        )
        # convert to numpy
        sampled_trajectory = sampled_trajectory.cpu().numpy().astype(np.float64)
        sampled_probability = sampled_probability.cpu().numpy().astype(np.float64)
        sorted_candidate_trajectories = sorted_candidate_trajectories.cpu().numpy().astype(np.float64)

        # get the control
        throttle, steer, brake = self.get_control(env_id=env_id, CBV_id=CBV_id, center_state=CBV_state, local_trajectory=sampled_trajectory)

        # grpo require the group advantage
        advantage_infos, old_group_logits, ref_group_logits = (
            (None, None, None) if self.mode == 'eval' else self._get_group_infos(
                pluto_feature_data, pluto_output, ref_pluto_output,
                CBV_history_states, CBV_obs, env_id, CBV_id, index
            )
        )

        if self._render:
            self._render_data[env_id]["CBV_states"][CBV_id] = CBV_state
            self._render_data[env_id]["route_ids_list"].append(CBV_obs['route_ids'])
            self._render_data[env_id]["reference_lines_list"].append(CBV_obs['reference_lines'])
            self._render_data[env_id]["route_waypoints_list"].append(CBV_obs['route_waypoints'])
            self._render_data[env_id]["interaction_wp_list"].append(CBV_obs['interaction_wp'])
            self._render_data[env_id]["planning_trajectory_list"].append(sampled_trajectory)
            self._render_data[env_id]["candidate_trajectories_list"].append(sorted_candidate_trajectories)
            self._render_data[env_id]["predictions_list"].append(predictions)

        return (throttle, steer, brake), old_group_logits, ref_group_logits, advantage_infos
    
    def _get_group_infos(self, pluto_feature_data, pluto_output, ref_pluto_output, CBV_history_states, CBV_obs, env_id, CBV_id, index):
        # group advantage info
        raw_trajectories = pluto_output["trajectory"][index]  # [padded_R, M, T, 6]
        raw_probability = pluto_output["probability"][index]  # [padded_R, M]
        ref_line_pos = pluto_feature_data["reference_line"]["position"][index]  # [padded_R, Ts_r, 2]
        ref_line_angle = pluto_feature_data["reference_line"]["orientation"][index]  # [padded_R, Ts_r]
        ref_line_valid_mask = pluto_feature_data["reference_line"]["valid_mask"][index]  # [padded_R, Ts_r]
        r_valid_mask = ref_line_valid_mask.any(-1)  # [padded_R, ]

        # only pick valid R index
        valid_trajectories = raw_trajectories[r_valid_mask]  # [Valid_R, M, T, 6]
        valid_probability = raw_probability[r_valid_mask]    # [Valid_R, M]
        ref_line_pos = ref_line_pos[r_valid_mask]  # [Valid_R, Ts_r, 2]
        ref_line_angle = ref_line_angle[r_valid_mask]   # [Valid_R, Ts_r]

        # only pick valid time index for ref_line
        ref_line_pos = [pos[mask] for pos, mask in zip(ref_line_pos, ref_line_valid_mask)]
        ref_line_angle = [angle[mask] for angle, mask in zip(ref_line_angle, ref_line_valid_mask)]

        dtype, device = valid_trajectories.dtype, valid_trajectories.device

        # other agents related info
        raw_predictions = pluto_output["output_prediction"][index]    # [padded_N, T, 5]
        n_valid_mask = pluto_feature_data["agent"]["valid_mask"][index, 1:, :].any(-1)  # [padded_N, ]
        valid_predictions = raw_predictions[n_valid_mask]  # [Valid_N, T, 5]

        ego_id = CarlaDataProvider.get_ego_vehicle_by_env_id(env_id).id
        nearby_actors = CarlaDataProvider.get_CBV_nearby_agents(ego_id, CBV_id)[:self.virtual_max_agent]
        others_history_states = [CarlaDataProvider.get_history_state(agent) for agent in nearby_actors]
        others_history_features = self.history_feature_builder.transfer_others_states_to_features(
            others_history_states, dtype=dtype, device=device
        )  # [Th, N, C2]
        others_cur_actions = get_agents_actions(nearby_actors, dtype=dtype, device=device)  # [N, 3]

        # precalculate the map features
        map_api: CarlaMap = CarlaDataProvider.get_map_api()
        map_objects = map_api.query_proximal_map_data(Point(CBV_history_states[-1].center.array), self.virtual_map_radius)
        map_features = self.virtual_feature_builder.get_map_features(
            map_objects=map_objects,
            road_ids=set(CBV_obs['route_ids']['road_ids']),
            cur_loc=CBV_history_states[-1].center.array,
            device=device
        )
        map_polygons = {
            obj.token_id: obj.simplified_polygon
            for k in DRIVABLE_AREA
            for obj in map_objects.get(k, [])
            if obj.simplified_polygon is not None
        }

        CBV_history_features = self.history_feature_builder.transfer_center_states_to_features(
            CBV_history_states, dtype=dtype, device=device
        )  # [Th, C1]

        # pre-calculate the virtual reference line features
        ref_features = self.virtual_feature_builder.get_reference_line_features(
            reference_lines=CBV_obs['reference_lines'],  # [BG, R, Tref, 3]
            device=device,
        )
        
        advantage_infos = {
            'center_history_features': CBV_history_features,
            'trajectories': valid_trajectories,
            'probabilities': valid_probability,
            'predictions': valid_predictions,
            'ref_line_pos': ref_line_pos,
            'ref_line_angle': ref_line_angle,
            'others_history_features': others_history_features,
            'others_cur_actions': others_cur_actions,
            'map_features': map_features,
            'map_polygons': map_polygons,
            'ref_features': ref_features,
        }
        # old group logits part
        valid_probability = valid_probability.cpu().numpy()
        old_group_logits = {
            'logits': valid_probability,  # [Valid_R, M]
            'valid_mask': np.ones_like(valid_probability, dtype=np.bool_)  # [Valid_R, M]
        }


        # reference model part
        ref_probability = ref_pluto_output["probability"][index].cpu().numpy()  # [padded_R, M]
        valid_ref_probability = ref_probability[r_valid_mask.cpu().numpy()]

        ref_group_logits = {
            'logits': valid_ref_probability,  # [Valid_R, M]
            'valid_mask': np.ones_like(valid_ref_probability, dtype=np.bool_)  # [Valid_R, M]
        }
        
        return advantage_infos, old_group_logits, ref_group_logits