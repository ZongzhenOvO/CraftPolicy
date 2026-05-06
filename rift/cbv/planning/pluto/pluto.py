#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : pluto.py
@Date    : 2024/10/24
'''
from collections import defaultdict
import torch
import numpy as np
import numpy.typing as npt

from typing import Any, Dict, List, Tuple

from rift.cbv.planning.base_policy import CBVBasePolicy
from rift.cbv.planning.pluto.feature_builder.pluto_feature import PlutoFeature
from rift.cbv.planning.pluto.model.pluto_model import PlanningModel
from rift.cbv.planning.pluto.controller.pid_controller import PIDController
from rift.cbv.planning.trajectory_sampler import TRAJECTORY_SAMPLERS
from rift.cbv.planning.trajectory_sampler.greedy_sampler import GreedySampler
from rift.scenario.carla_data_provider import CarlaDataProvider
from rift.util.nuplan_state_utils import CarlaAgentState
from rift.util.logger import Logger
from rift.util.torch_util import CUDA, get_device_name


class PLUTO(CBVBasePolicy):
    name = 'pluto'
    type = 'il'

    def __init__(self, config, logger: Logger):
        super().__init__(config, logger)
        self.logger = logger
        self.radius = config['obs']['radius']
        self.num_scenario = config['num_scenario']

        self._use_prediction = config['use_prediction']
        self._ckpt_path = config['ckpt_path']
        
        self._frame_rate = config['frame_rate']  # default 10 fps
        self._step_interval = 1.0 / self._frame_rate  # default 0.1s
        self.device = get_device_name()

        # pluto uses the greedy sampler by default
        self.traj_sampler = TRAJECTORY_SAMPLERS[self.config["traj_sampler"]["eval"]["name"]](
            num_scenario=self.num_scenario,
            **self.config["traj_sampler"]["eval"]
        )
        
        # the pluto model for inference
        self.pluto_model = CUDA(PlanningModel(
            radius=self.radius,
            for_execution=True, 
            use_prediction=self._use_prediction)
        )

        # the PID controller dict (each CBV need a unique PID controller)
        self.controllers = defaultdict(lambda: defaultdict(lambda: PIDController(sample_interval=self._frame_rate)))

        # render
        self._render = config['need_video_render']
        if self._render:
            self.reset_render_data()

    def reset_render_data(self):
        self._render_data = {env_id: {
            "ego_states": {},
            "nearby_agents_states": {},
            "CBV_states": {},
            "route_ids_list": [],
            "reference_lines_list": [],
            "route_waypoints_list": [],
            "interaction_wp_list": [],
            "planning_trajectory_list": [],
            "candidate_trajectories_list": [],
            "predictions_list": [],
        } for env_id in range(self.num_scenario)}

    def set_mode(self, mode):
        self.mode = mode
        if mode == 'train':
            raise ValueError(f'Pluto policy not support training mode.')
        elif mode == 'eval':
            self.pluto_model.eval()
        else:
            raise ValueError(f'Unknown mode {mode}')

    def get_action(self, CBVs_obs_list, infos, deterministic=False) -> Dict[str, List[Dict[Any, Any]]]:
        CBVs_action = [{} for _ in range(self.num_scenario)]

        for info, CBVs_obs in zip(infos, CBVs_obs_list):
            if not CBVs_obs:
                continue
            
            env_id = info['env_id']
            pluto_feature_data = PlutoFeature.collate([CBV_obs['raw_pluto_feature'] for CBV_obs in CBVs_obs.values()]).to_device(self.device).data
            with torch.inference_mode():
                pluto_output = self.pluto_model(pluto_feature_data)
            for index, (CBV_id, CBV_obs) in enumerate(CBVs_obs.items()):
                CBVs_action[env_id][CBV_id] = self._get_action(pluto_feature_data, pluto_output, CBV_obs, env_id, CBV_id, index)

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
        }
        return data
    
    def _clean_CBVs(self, infos, CBVs_obs_list):
        for info, CBVs_obs in zip(infos, CBVs_obs_list):
            env_id = info['env_id']
            active_ids = set(CBVs_obs.keys())
            if env_id in self.controllers:
                # remove unused CBVs and keep default controller
                for cbv_id in list(self.controllers[env_id].keys()):
                    if cbv_id not in active_ids:
                        del self.controllers[env_id][cbv_id]
                
                if not self.controllers[env_id]:
                    del self.controllers[env_id]

    def get_render_data(self, env_id):
        return self._render_data[env_id]

    def load_infer_checkpoint(self, checkpoint: str, device_name: str):
        ckpt = torch.load(checkpoint, map_location=device_name)
        state_dict = {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items()}
        return state_dict
    
    def load_train_checkpoint(self, checkpoint: str, device_name: str):
        ckpt = torch.load(checkpoint, map_location=device_name)
        return ckpt['state_dict']

    def load_model(self, resume=True):
        # load the model
        self.pluto_model.load_state_dict(self.load_infer_checkpoint(self._ckpt_path, device_name=self.device))
    
    def save_model(self, episode):
        raise NotImplementedError()
    
    def _get_action(self, pluto_feature_data, pluto_output, CBV_obs, env_id, CBV_id, index):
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

        if self._render:
            self._render_data[env_id]["CBV_states"][CBV_id] = CBV_state
            self._render_data[env_id]["route_ids_list"].append(CBV_obs['route_ids'])
            self._render_data[env_id]["reference_lines_list"].append(CBV_obs['reference_lines'])
            self._render_data[env_id]["route_waypoints_list"].append(CBV_obs['route_waypoints'])
            self._render_data[env_id]["interaction_wp_list"].append(CBV_obs['interaction_wp'])
            self._render_data[env_id]["planning_trajectory_list"].append(sampled_trajectory)
            self._render_data[env_id]["candidate_trajectories_list"].append(sorted_candidate_trajectories)
            self._render_data[env_id]["predictions_list"].append(predictions)

        return throttle, steer, brake
    

    def get_control(self, env_id, CBV_id, center_state: CarlaAgentState, local_trajectory: np.ndarray) -> Tuple[float, float, float]:
        local_pos = local_trajectory[:, :2]  # only take the position info

        speed = center_state.dynamic_car_state.center_velocity_2d.magnitude()  # center forward speed

        controller = self.controllers[env_id][CBV_id]
        
        # get the PID control
        throttle, steer, brake = controller.control_pid(local_pos, speed)

        return throttle, steer, brake
    
    def _rebase_trajectories(self, candidate_trajectories: torch.Tensor) -> torch.Tensor:
        """
        Rebase the candidate trajectories to the local coordinate system of the ego vehicle.
        The first point location of the trajectory is the origin of the ego vehicle coordinate system,
        and the heading is aligned with the rear axle of the ego vehicle.
        """
        origin_pos = candidate_trajectories[..., 0, :2][..., None, :]
        origin_heading = candidate_trajectories[..., 0, 2][..., None]

        pos = candidate_trajectories[..., :2] - origin_pos
        heading = candidate_trajectories[..., 2] - origin_heading

        return torch.cat([pos, heading[..., None]], dim=-1)
