#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : sft_pluto.py
@Date    : 2024/12/16
'''
import gc
import re
from typing import Any, Dict, List
import hydra
import numpy as np
import torch
import hydra._internal.instantiate._instantiate2
from pathlib import Path

import wandb
from rift.cbv.planning.fine_tuner.training_builder import TrainingEngine, build_training_engine
from rift.cbv.planning.fine_tuner.sft.teacher.teacher_model import TeacherModel
from rift.cbv.planning.pluto.feature_builder.pluto_feature import PlutoFeature
from rift.cbv.planning.pluto.model.pluto_model import PlanningModel
from rift.cbv.planning.pluto.pluto import PLUTO
from rift.cbv.planning.route_planner.route_planner import CBVRoutePlanner
from rift.cbv.planning.trajectory_sampler import TRAJECTORY_SAMPLERS
from rift.gym_carla.buffer.cbv_rollout_buffer import CBVRolloutBuffer
from rift.scenario.carla_data_provider import CarlaDataProvider
from rift.util.torch_util import CUDA

# Instantiation related symbols
instantiate = hydra._internal.instantiate._instantiate2.instantiate


class SFTPluto(PLUTO):
    name = 'sft_pluto'
    type = 'sft'

    def __init__(self, config, logger):
        super().__init__(config, logger)
        self.config_path = config['sft_config_path']
        self.config_name = config['sft_config_name']
        self.model_path = Path(config['ROOT_DIR']) / config['model_path']
        self.cbv_recog = config['cbv_recog']
        self.seed = config['seed']
        self.pretrain_seed = config['pretrain_seed']
        self.checkpoint = None

        hydra.initialize(config_path=self.config_path, version_base=None)
        overrides = [
            f"+output_dir={self.logger.output_dir}",
            f"custom_trainer.params.frame_rate={self._frame_rate}",
            f"+name={self.logger.output_dir.name}",
        ] + config['unknown']
        self.cfg = hydra.compose(
            config_name=self.config_name,
            overrides=overrides
        )
        self.params = self.cfg.custom_trainer.params
        self.initial_lr = self.params.lr  # initial learning rate

        self.CBV_model_name = self.logger.CBV_model_name  # model name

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
            "CBV_teacher_infos": {},
        } for env_id in range(self.num_scenario)}
    
    def set_mode(self, mode):
        self.mode = mode
        if mode == 'train':
            # train model
            self.train_model = CUDA(PlanningModel(radius=self.radius, use_prediction=self._use_prediction))
            self.train_model.train()
            # inference model
            self.pluto_model.eval()
            # teacher model (pdm_lite) for training
            self.teacher_model = TeacherModel(self.config, self.logger)
            # initialize the trajectory sampler
            self.traj_sampler = TRAJECTORY_SAMPLERS[self.config["traj_sampler"]["train"]["name"]](
                num_scenario=self.num_scenario,
                **self.config["traj_sampler"]["train"]
            )
        elif mode == 'eval':
            # only inference model
            self.pluto_model.eval()
            self.teacher_model = None
            # initialize the trajectory sampler
            self.traj_sampler = TRAJECTORY_SAMPLERS[self.config["traj_sampler"]["eval"]["name"]](
                num_scenario=self.num_scenario,
                **self.config["traj_sampler"]["eval"]
            )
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
                # get the action for the inference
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

        data = {
            'CBVs_actions': CBVs_action,
        }
            
        # get the teacher info for the training
        if self.mode == 'train':
            CBVs_teacher_infos = [{} for _ in range(self.num_scenario)]
            CBV_id_set = set()
            for info, CBVs_obs in zip(infos, CBVs_obs_list):
                env_id = info['env_id']
                CBV_id_set.update(CBVs_obs.keys())
                CBVs_teacher_infos[env_id] = {
                    CBV_id: self._get_teacher_infos(CBV_id, env_id)
                    for CBV_id in CBVs_obs.keys()
                }
                if self._render:
                    self._render_data[env_id]["CBV_teacher_infos"] = CBVs_teacher_infos[env_id]
            # clean unused teacher model
            self._clean_teacher_model(CBV_id_set)
            data['CBVs_teacher_infos'] = CBVs_teacher_infos

        # clean useless CBVs
        self._clean_CBVs(infos, CBVs_obs_list)

        return data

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

    def _get_teacher_infos(self, CBV_id, env_id):
        assert self.teacher_model is not None, "Teacher model is not initialized"
        # initialize for specific CBV
        CBV = CarlaDataProvider.get_actor_by_id(CBV_id)
        if CBV_id not in self.teacher_model.get_keys():
            route_elements, _, _ = self.route_planners[env_id].get_rest_route(CBV)
            self.teacher_model.add_CBV(CBV, route_elements, CBV_id)
        
        # get the infos from the teacher model
        info = self.teacher_model.get_info(CBV, CBV_id)
        return info

    def _clean_teacher_model(self, CBV_id_set: set):
        unused_ids = self.teacher_model.get_keys() - CBV_id_set
        for CBV_id in unused_ids:
            self.teacher_model.clean_CBV(CBV_id)

    def get_render_data(self, env_id):
        return self._render_data[env_id]

    def set_buffer(self, buffer, total_routes):
        self.buffer: CBVRolloutBuffer = buffer

    def train(self, e_i):
        self.logger.log('>> Starting fine-tuning...', color='yellow')
        # rebuild the training engine for each training
        dir_path = self.model_path / self.CBV_model_name

        # update the training cfg learning rate
        self.params.lr = max(self.initial_lr * (self.params.cl_lr_decay ** self.current_epoch), self.params.min_lr)  # decay the learning rate through close loop training

        # build the training engine
        training_engine: TrainingEngine = build_training_engine(
            cfg=self.cfg,
            dir_path=dir_path,
            carla_episode=e_i,
            torch_module_wrapper=self.train_model,  # copy the training pluto model
            buffer=self.buffer,
        )
        
        # load the current training model ckpt
        training_engine.lightning_module.load_state_dict(self.load_train_checkpoint(self.checkpoint, device_name=self.device))

        # starting training
        training_engine.trainer.fit(model=training_engine.lightning_module, datamodule=training_engine.datamodule)

        if wandb.run is not None:
            wandb.finish()  # finish the wandb run

        # update the latest ckpt
        self.update_training_ckpt()
        
        # update inference model parameters
        self.pluto_model.load_state_dict(self.load_infer_checkpoint(self.checkpoint, device_name=self.device))

        # clean the GPU memory
        del training_engine
        gc.collect()
        torch.cuda.empty_cache()
        # reset buffer
        self.buffer.reset_buffer()
        self.logger.log('>> Finishing fine-tuning...', color='yellow')

    def update_training_ckpt(self):
        load_dir = self.model_path / self.CBV_model_name
        try:
            pattern = re.compile(r"carla_episode=(\d+)")
            episode_files = sorted(
                load_dir.glob("*.ckpt"),
                key=lambda file: int(pattern.search(file.stem).group(1)),
                reverse=True
            )
            self.current_epoch = len(episode_files)
            if episode_files:
                self.checkpoint = episode_files[0].as_posix()  # use the most recent model
                self.logger.log(f"Updated checkpoint: {episode_files[0].name}", 'green')
            else:
                self.logger.log("No checkpoint files found.", 'yellow')

        except (AttributeError, ValueError, Exception) as e:
            self.logger.log(f"Error processing checkpoint files: {e}", 'red')
            raise

    def load_model(self, resume=True):
        load_dir = self.model_path / self.CBV_model_name
        episode_files = list(load_dir.glob(f"*.ckpt"))

        if resume and episode_files:
            latest_file = max(
                episode_files,
                key=lambda file: int(re.search(r"carla_episode=(\d+)", file.stem).group(1))
            )
            self.checkpoint = latest_file.as_posix()  # use the latest model
            self.continue_episode = int(re.search(r"carla_episode=(\d+)", latest_file.stem).group(1))
            self.current_epoch = len(episode_files)  # update the current epoch
            self.logger.log(f">> Loading {self.name} model from {latest_file.name}", 'yellow')
        else:
            if not resume:
                self.logger.log(f">> Clearning all the data in {load_dir}", 'red')
                for file in episode_files:
                    file.unlink()  # remove all the model files
            self.checkpoint = self.config['ckpt_path']  # use the pretrained checkpoint of pluto
            self.logger.log(f">> Using Pluto pretrained model", 'yellow')
            self.continue_episode = 0
            self.current_epoch = 0
        
        # the inference model
        self.pluto_model.load_state_dict(self.load_infer_checkpoint(self.checkpoint, device_name=self.device))

    def save_model(self, episode):
        pass

    def finish(self):
        if wandb.run is not None:
            wandb.finish()

