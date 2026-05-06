#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : e2e_agent.py
@Date    : 2025/05/8
'''
from pathlib import Path
from typing import Dict, List, Optional
import re

import numpy as np
from mmcv import Config
from mmcv.models.builder import build_model

from rift.ego.base_policy import EgoBasePolicy
from rift.ego.b2d.utils.agent_wrapper import AgentWrapper, validate_sensor_configuration
from rift.ego.b2d.utils.config_utils import override_cfg
from rift.ego.fine_tuner.utils import (
    find_latest_checkpoint,
    load_actor_weights_from_checkpoint,
    resolve_fine_tuner_spec,
)
from rift.scenario.tools.route_scenario_configuration import RouteScenarioConfiguration
from rift.util.logger import Logger
from rift.util.torch_util import get_device_name


class E2E_Agent(EgoBasePolicy):
    name = 'e2e'
    type = 'learnable'

    def __init__(self, config: Dict, logger: Logger):
        super().__init__(config, logger)
        self.logger = logger
        self.device = get_device_name()
        self.planner_list: List[AgentWrapper] = []
        self.ckpt_path = config['ckpt_path']
        self.save_result = config['save_eval_result']
        self.mode = config['mode']

        self.model_path = Path(config['ROOT_DIR']) / config['model_path']
        self.ego_model_name = logger.ego_model_name
        self.model = None  # the e2e model
        self._last_loaded_ckpt: Optional[str] = None

        # setup e2e config
        self.cfg = Config.fromfile(config['config_path'])

        # resolve fine-tuner context (for data requirements / overrides)
        self.ft_spec = resolve_fine_tuner_spec(self.config, self.logger)
        if self.ft_spec and self.mode == 'collect_data':
            self.cfg = override_cfg(self.cfg, self.ft_spec.override_params)

    def set_mode(self, mode):
        self.mode = mode

    def set_buffer(self, buffer, total_routes):
        self.buffer = buffer
        self.total_routes = total_routes

    def train(self, e_i):
        raise RuntimeError(
            "E2E agents no longer own fine-tuning. Please use rift/ego/fine_tuner/train.py for training."
        )

    def get_action(self, obs, infos, deterministic=False) -> Dict[str, np.ndarray]:
        actions = {}
        actions_log_prob = {}
        actions_mode = {}
        for i, info in enumerate(infos):
            env_id = info['env_id']
            # select the planner that matches the env_id
            wrapper_planner: AgentWrapper = self.planner_list[env_id]
            # no inference, just take the pre-inferenced action
            action, action_log_prob, action_mode = wrapper_planner.get_action()
            actions[env_id] = action
            actions_log_prob[env_id] = action_log_prob
            actions_mode[env_id] = action_mode

        data = {
            'ego_action': actions,
            'ego_action_log_prob': actions_log_prob,
            'ego_action_mode': actions_mode,
        }

        return data

    def get_render_data(self, env_id):
        wrapper_planner: AgentWrapper = self.planner_list[env_id]
        render_data = wrapper_planner.get_render_data()
        return render_data
    
    def _get_latest_finetuned_ckpt(self):
        ckpt_dir = self.model_path / self.ego_model_name if self.ego_model_name else None
        if not ckpt_dir:
            return None
        return find_latest_checkpoint(ckpt_dir)

    def _get_finetuned_ckpt_by_iteration(self, iteration: int):
        if iteration <= 0:
            return None
        ckpt_dir = self.model_path / self.ego_model_name if self.ego_model_name else None
        if not ckpt_dir or not ckpt_dir.exists():
            return None
        for ckpt_path in ckpt_dir.glob('*.ckpt'):
            matched = re.search(r"iteration=(\d+)", ckpt_path.stem)
            if matched and int(matched.group(1)) == iteration:
                return ckpt_path
        return None

    def load_model(self, resume=True):
        """Load the E2E model for inference."""
        ckpt_path = (
            self._get_latest_finetuned_ckpt()
            if resume else None
        ) or self.ckpt_path
        
        load_actor_weights_from_checkpoint(self.model, ckpt_path, self.logger)

        self.model.to(self.device)
        self.model.eval()
        self._last_loaded_ckpt = str(ckpt_path)

    def refresh_latest_checkpoint(self):
        """Reload weights if a newer fine-tuned checkpoint is available."""
        latest_ckpt = self._get_latest_finetuned_ckpt()
        if latest_ckpt is None:
            # no fine-tuned checkpoint found
            return

        latest_str = str(latest_ckpt)
        if self._last_loaded_ckpt == latest_str:
            # already up-to-date
            return

        # load the new checkpoint
        load_actor_weights_from_checkpoint(self.model, latest_ckpt, self.logger)
        self.model.to(self.device)
        self.model.eval()
        self._last_loaded_ckpt = latest_str

    def get_policy_version(self):
        ckpt = self._last_loaded_ckpt or ""
        matched = re.search(r"iteration=(\d+)", ckpt)
        return int(matched.group(1)) if matched else 0

    def refresh_checkpoint_by_iteration(self, iteration: int):
        if iteration <= 0 or self.get_policy_version() == iteration:
            return
        ckpt_path = self._get_finetuned_ckpt_by_iteration(iteration)
        if ckpt_path is None:
            return
        load_actor_weights_from_checkpoint(self.model, ckpt_path, self.logger)
        self.model.to(self.device)
        self.model.eval()
        self._last_loaded_ckpt = str(ckpt_path)

    def set_route_planner(self, route_planner, env_id):
        self.route_planners[env_id] = route_planner
        # reset the global route planner for the e2e planner
        self.planner_list[env_id].agent().set_global_route_planner(route_planner)

    def clean_up(self):
        for planner in self.planner_list:
            planner.cleanup()
            planner.agent().cleanup()
            planner.agent().reset()
        
        self.ego_vehicles = []


class VAD(E2E_Agent):
    name = 'vad'
    type = 'learnable'

    def __init__(self, config: Dict, logger: Logger):
        super().__init__(config, logger)
        from rift.ego.b2d.team_code.vad_b2b_agent import VadAgent

        # build e2e model
        self.model = build_model(self.cfg.model, train_cfg=self.cfg.get('train_cfg'), test_cfg=self.cfg.get('test_cfg'))

        for _ in range(config['num_scenario']):
            # init the VAD planner
            planner = VadAgent(
                cfg=self.cfg,
                model=self.model,
                save_result=self.save_result,
                mode=self.mode,
                logger=self.logger
                )
            # validate the sensor configuration
            sensors = planner.sensors()
            track = planner.track 
            validate_sensor_configuration(sensors, track, 'SENSORS')
            # store the wrapper planner
            wrapper_planner = AgentWrapper(planner)
            self.planner_list.append(wrapper_planner)

    def add_ego_and_route(self, ego_vehicle, info, scenario_config: RouteScenarioConfiguration):
        # add ego vehicle
        self.ego_vehicles.append(ego_vehicle)
        
        # extract the corresponding planner
        wrapper_planner: AgentWrapper = self.planner_list[info['env_id']]

        # set e2e ego planner
        planner = wrapper_planner.agent()
        gps_route = info['gps_route']  # the gps route
        route = info['route']  # the world coord route
        # AV planner setup
        town = scenario_config.town
        route_index = f"{scenario_config.name}_rep_{scenario_config.repetition_index}"

        save_path = self.logger.output_dir / str(town) / 'e2e_av'
        planner.set_global_plan(gps_route, route, ego_vehicle)
        planner.setup(save_path=save_path, route_index=route_index)
        # AV planner wrapper setup
        wrapper_planner.setup_sensors(ego_vehicle)


class UniAD(E2E_Agent):
    name = 'uniad'
    type = 'learnable'

    def __init__(self, config: Dict, logger: Logger):
        super().__init__(config, logger)
        from rift.ego.b2d.team_code.uniad_b2d_agent import UniadAgent

        # build e2e model
        self.model = build_model(self.cfg.model, train_cfg=self.cfg.get('train_cfg'), test_cfg=self.cfg.get('test_cfg'))

        for _ in range(config['num_scenario']):
            # init the UniAD planner
            planner = UniadAgent(
                cfg=self.cfg,
                model=self.model,
                save_result=self.save_result,
                mode=self.mode,
                logger=self.logger
                )
            # validate the sensor configuration
            sensors = planner.sensors()
            track = planner.track 
            validate_sensor_configuration(sensors, track, 'SENSORS')
            # store the wrapper planner
            wrapper_planner = AgentWrapper(planner)
            self.planner_list.append(wrapper_planner)

    def add_ego_and_route(self, ego_vehicle, info, scenario_config: RouteScenarioConfiguration):
        # add ego vehicle
        self.ego_vehicles.append(ego_vehicle)

        # extract the corresponding planner
        wrapper_planner: AgentWrapper = self.planner_list[info['env_id']]

        # set e2e ego planner
        planner = wrapper_planner.agent()
        gps_route = info['gps_route']  # the gps route
        route = info['route']  # the world coord route
        # AV planner setup
        town = scenario_config.town
        route_index = f"{scenario_config.name}_rep_{scenario_config.repetition_index}"

        save_path = self.logger.output_dir / str(town) / 'e2e_av'
        planner.set_global_plan(gps_route, route, ego_vehicle)
        planner.setup(save_path=save_path, route_index=route_index)
        # AV planner wrapper setup
        wrapper_planner.setup_sensors(ego_vehicle)


class SparseDrive(E2E_Agent):
    name = 'sparsedrive'
    type = 'learnable'

    def __init__(self, config: Dict, logger: Logger):
        super().__init__(config, logger)
        from rift.ego.b2d.team_code.sparsedrive_b2d_agent import SparseDriveAgent

        # build e2e model
        self.model = build_model(self.cfg.model, train_cfg=self.cfg.get('train_cfg'), test_cfg=self.cfg.get('test_cfg'))

        for _ in range(config['num_scenario']):
            # init the SparseDrive planner
            planner = SparseDriveAgent(
                cfg=self.cfg,
                model=self.model,
                save_result=self.save_result,
                mode=self.mode,
                logger=self.logger
                )
            # validate the sensor configuration
            sensors = planner.sensors()
            track = planner.track 
            validate_sensor_configuration(sensors, track, 'SENSORS')
            # store the wrapper planner
            wrapper_planner = AgentWrapper(planner)
            self.planner_list.append(wrapper_planner)

    def add_ego_and_route(self, ego_vehicle, info, scenario_config: RouteScenarioConfiguration):
        # add ego vehicle
        self.ego_vehicles.append(ego_vehicle)
        
        # extract the corresponding planner
        wrapper_planner: AgentWrapper = self.planner_list[info['env_id']]

        # set e2e ego planner
        planner = wrapper_planner.agent()
        gps_route = info['gps_route']  # the gps route
        route = info['route']  # the world coord route
        # AV planner setup
        town = scenario_config.town
        route_index = f"{scenario_config.name}_rep_{scenario_config.repetition_index}"

        save_path = self.logger.output_dir / str(town) / 'e2e_av'
        planner.set_global_plan(gps_route, route, ego_vehicle)
        planner.setup(save_path=save_path, route_index=route_index)
        # AV planner wrapper setup
        wrapper_planner.setup_sensors(ego_vehicle)


class HiPAD(E2E_Agent):
    name = 'hip_ad'
    type = 'learnable'

    def __init__(self, config: Dict, logger: Logger):
        super().__init__(config, logger)
        from rift.ego.b2d.team_code.hipad_b2d_agent import HiPADAgent

        # build e2e model
        self.model = build_model(self.cfg.model, train_cfg=self.cfg.get('train_cfg'), test_cfg=self.cfg.get('test_cfg'))

        for _ in range(config['num_scenario']):
            # init the HiPAD planner
            planner = HiPADAgent(
                cfg=self.cfg,
                model=self.model,
                save_result=self.save_result,
                mode=self.mode,
                logger=self.logger
                )
            # validate the sensor configuration
            sensors = planner.sensors()
            track = planner.track 
            validate_sensor_configuration(sensors, track, 'SENSORS')
            # store the wrapper planner
            wrapper_planner = AgentWrapper(planner)
            self.planner_list.append(wrapper_planner)

    def add_ego_and_route(self, ego_vehicle, info, scenario_config: RouteScenarioConfiguration):
        # add ego vehicle
        self.ego_vehicles.append(ego_vehicle)
        
        # extract the corresponding planner
        wrapper_planner: AgentWrapper = self.planner_list[info['env_id']]

        # set e2e ego planner
        planner = wrapper_planner.agent()
        gps_route = info['gps_route']  # the gps route
        route = info['route']  # the world coord route
        # AV planner setup
        town = scenario_config.town
        route_index = f"{scenario_config.name}_rep_{scenario_config.repetition_index}"

        save_path = self.logger.output_dir / str(town) / 'e2e_av'
        planner.set_global_plan(gps_route, route, ego_vehicle)
        planner.setup(save_path=save_path, route_index=route_index)
        # AV planner wrapper setup
        wrapper_planner.setup_sensors(ego_vehicle)


class MindDrive(E2E_Agent):
    name = 'mind_drive'
    type = 'learnable'

    def __init__(self, config: Dict, logger: Logger):
        super().__init__(config, logger)
        from rift.ego.b2d.team_code.minddrive_b2d_agent import MinddriveAgent

        # build e2e model
        self.model = build_model(self.cfg.model, train_cfg=self.cfg.get('train_cfg'), test_cfg=self.cfg.get('test_cfg'))

        for _ in range(config['num_scenario']):
            planner = MinddriveAgent(
                cfg=self.cfg,
                model=self.model,
                save_result=self.save_result,
                mode=self.mode,
                logger=self.logger,
            )
            sensors = planner.sensors()
            track = planner.track
            validate_sensor_configuration(sensors, track, 'SENSORS')
            wrapper_planner = AgentWrapper(planner)
            self.planner_list.append(wrapper_planner)

    def add_ego_and_route(self, ego_vehicle, info, scenario_config: RouteScenarioConfiguration):
        # add ego vehicle
        self.ego_vehicles.append(ego_vehicle)

        # extract the corresponding planner
        wrapper_planner: AgentWrapper = self.planner_list[info['env_id']]
        
        # set e2e ego planner
        planner = wrapper_planner.agent()
        gps_route = info['gps_route']
        route = info['route']
        # AV planner setup
        town = scenario_config.town
        route_index = f"{scenario_config.name}_rep_{scenario_config.repetition_index}"

        save_path = self.logger.output_dir / str(town) / 'e2e_av'
        planner.set_global_plan(gps_route, route, ego_vehicle)
        planner.setup(save_path=save_path, route_index=route_index)
        # AV planner wrapper setup
        wrapper_planner.setup_sensors(ego_vehicle)
