#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : carla_runner.py
@Date    : 2023/10/4
"""
import time
import re
import numpy as np
from typing import Dict, List
from pathlib import Path

from rift.cbv.planning.base_policy import CBVBasePolicy
from rift.util.nuplan_map_utils import CarlaMap
from rift.cbv.recognition.base_cbv import BaseCBVRecog
from rift.ego.base_policy import EgoBasePolicy
from rift.gym_carla.buffer.cbv_rollout_buffer import CBVRolloutBuffer
from rift.gym_carla.buffer.ego_rollout_buffer import EgoRolloutBuffer
from rift.gym_carla.envs.env_wrapper import VectorWrapper

from rift.ego import EGO_POLICY_LIST
from rift.cbv.planning import CBV_POLICY_LIST
from rift.cbv.recognition import CBV_RECOGNITION_LIST

from rift.scenario.scenario_data_parser import ScenarioDataParser
from rift.scenario.carla_data_provider import CarlaDataProvider
from rift.scenario.scenario_data_loader import EvalDataLoader, TrainDataLoader

from rift.scenario.statistics_manager import StatisticsManager
from rift.scenario.tools.route_manipulation import get_latlon_ref
from rift.scenario.tools.route_scenario_configuration import RouteScenarioConfiguration
from rift.scenario.tools.exception import CollectorStuck
from rift.util.logger import Logger


MODE_SEED = {
    'train_cbv': 2000,
    'collect_data': 3000,
    'eval': 4000
}

SYNC_DONE_PATTERN = re.compile(r"\.sync_round_done_(\d+)\.txt$")


class CarlaRunner:
    def __init__(self, client, traffic_manager, configs: List[Dict]):
        config, ego_config, cbv_config, cbv_recog_config, collect_data_config = configs
        self.config = config
        self.cbv_config = cbv_config
        self.ego_config = ego_config
        self.collect_data_config = collect_data_config
        self.current_map = None

        self.seed = config['seed']
        self.mode = config['mode']
        self.worker_id = config['worker_id']
        self.save_eval_result = config['save_eval_result']
        
        # per-process episode counter to enforce restart policy without being affected by resume index
        self.run_episode_counter = 0
        self.restart_episode = config['restart_episode']
        self.mode_seed = MODE_SEED[self.mode]

        self.num_scenario = config['num_scenario']  # default 1
        self.frame_rate = config['frame_rate']
        self.resume = config['resume']
        self.cbv_policy_name = cbv_config['policy_name']
        self.ego_policy_name = ego_config['policy_name']
        self.ego_ckpt_resume = not config['use_ego_pre_ckpt'] # load fine-tuned ego ckpt
        self.cbv_ckpt_resume = not config['use_cbv_pre_ckpt'] # load fine-tuned cbv ckpt

        # apply settings to carla
        self.client = client
        self.traffic_manager = traffic_manager
        self.world = None
        self.env = None
        self.render = config['render']  # trigger by record_video or e2e method required
        self.need_video_render = config['record_video']  # whether to record video

        self.env_params = {
            'mode': self.mode,  # the mode of the script
            'num_scenario': self.num_scenario,  # the number of scenarios
            'search_radius': 60,  # the default search radius
            'ego_policy_type': ego_config['policy_type'],  # ego policy type
            'cbv_policy_type': cbv_config['policy_type'],  # cbv policy type
            'ego_obs_type': ego_config['obs_type'],  # ego obs type for ego navigation
            'cbv_obs_type': cbv_config['obs_type'],  # cbv obs type for cbv navigation
            'collect_extra_data': collect_data_config['require_extra_data'],  # whether to collect extra data
            'collect_ego_obs_type': collect_data_config['ego_obs_type'],  # the ego obs type used in collecting data
            'save_eval_result': self.save_eval_result,  # whether to save extra evaluation result
            'ROOT_DIR': config['ROOT_DIR'],
            'need_video_render': self.need_video_render,  # whether to activate the render
            'signalized_junction': False,  # whether the signal controls the junction
            'warm_up_steps': 4,  # number of ticks after spawning the vehicles
            'img_size': [1280, 720],  # screen size of the camera image
            'acc_range': [-3.0, 3.0],  # continuous acceleration range
            'steer_range': [-0.3, 0.3],  # continuous steering angle range
            'out_lane_thres': 4,  # threshold for out of lane (meter)
            'desired_speed': 8,  # desired speed (m/s)
            'frame_rate': self.frame_rate,  # frame rate of the simulation
            'eval_live_log_interval': 10,  # interval of live_results write
        }

        # pass config from scenario to ego
        ego_config['mode'] = self.mode
        ego_config['desired_speed'] = self.env_params['desired_speed']
        ego_config['cbv_policy_name'] = cbv_config['policy_name']

        # pass config to cbv recog
        cbv_recog_config['desired_speed'] = self.env_params['desired_speed']

        # pass config from ego to cbv
        cbv_config['ego_policy'] = ego_config['policy_name']
        cbv_config['ego_obs_type'] = ego_config['obs_type']
        cbv_config['need_video_render'] = self.env_params['need_video_render']
        cbv_config['desired_speed'] = self.env_params['desired_speed']

        # pass config to collect_data
        collect_data_config['search_radius'] = self.env_params['search_radius']
        collect_data_config['acc_range'] = self.env_params['acc_range']
        collect_data_config['steer_range'] = self.env_params['steer_range']
        collect_data_config['ego_policy_type'] = ego_config['policy_type']

        CarlaDataProvider.set_desired_speed(self.env_params['desired_speed'])
        CarlaDataProvider.set_frame_rate(self.frame_rate)

        # define logger
        self.logger = Logger(configs)

        # prepare parameters
        if self.mode == 'train_cbv':
            self.save_freq = cbv_config['save_freq']
        elif self.mode == 'collect_data':
            self.data_path = self.collect_data_config['data_path']
        elif self.mode == 'eval':
            self.logger.log('>> Evaluation Mode, analyzing result', 'yellow')
        else:
            raise NotImplementedError(f"Unsupported mode: {self.mode}.")

        # define agent and scenario
        self.logger.log('>> Mode: ' + self.mode, color="yellow")
        self.logger.log('>> Ego planning method: ' + ego_config['policy_name'], color="yellow")
        self.logger.log('>> CBV planning method: ' + cbv_config['policy_name'], color="yellow")
        self.logger.log('>> CBV recognition method: ' + cbv_recog_config['type'], color="yellow")
        self.logger.log('>> ' + '-' * 40)

        # define ego policy, scenario policy
        self.ego_policy: EgoBasePolicy = EGO_POLICY_LIST[ego_config['policy_name']](ego_config, logger=self.logger)
        self.cbv_policy: CBVBasePolicy = CBV_POLICY_LIST[cbv_config['policy_name']](cbv_config, logger=self.logger)
        self.cbv_recog_policy: BaseCBVRecog = CBV_RECOGNITION_LIST[cbv_recog_config['type']](cbv_recog_config, logger=self.logger)

    def _init_world(self, town):
        self.logger.log(f">> Initializing carla world: {town}")
        self.world = self.client.load_world(town, reset_settings=False)
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / self.frame_rate
        settings.no_rendering_mode = not self.render
        settings.tile_stream_distance = 800   # used for large map (currently don't support multi-scenareio)
        settings.actor_active_distance = 800  # used for large map (currently don't support multi-scenareio)
        self.world.apply_settings(settings)
        
        CarlaDataProvider.set_client(self.client)
        CarlaDataProvider.set_world(self.world, town)
        CarlaDataProvider.set_traffic_manager_port(self.config['tm_port'])

        # Wait for the world to be ready
        self.world.tick()

        # deterministic mode for reproducing
        self.traffic_manager.set_random_device_seed(self.seed)
        # # set the global distance to leading vehicle
        # self.traffic_manager.set_global_distance_to_leading_vehicle(8)
        # # change the percentage of speed difference, negative value means exceed the speed limit
        # self.traffic_manager.global_percentage_speed_difference(-20)
        # Carla Map API init
        CarlaDataProvider.set_map_api(CarlaMap(carla_town_name=town))
        # Carla GPS info
        CarlaDataProvider.set_gps_info(get_latlon_ref(self.world))
        # set for cbv recognition
        self.cbv_recog_policy.set_world()

    def _check_and_maybe_restart(self, data_loader):
        self.run_episode_counter += 1
        if self.restart_episode > 0 and self.run_episode_counter >= self.restart_episode and len(data_loader) > 0:
            raise CollectorStuck(
                f">> Forcing restart after {self.restart_episode} episodes in current run. "
                f"Remaining scenarios: {len(data_loader)}"
            )

    def _sync_root(self, buffer: EgoRolloutBuffer) -> Path:
        return Path(buffer.get_snapshot_dir(self.data_path))

    def _infer_sync_round(self, sync_root: Path) -> int:
        rounds = []
        for done_file in sync_root.glob(".sync_round_done_*.txt"):
            matched = SYNC_DONE_PATTERN.match(done_file.name)
            if matched:
                rounds.append(int(matched.group(1)))
        return (max(rounds) + 1) if rounds else 0

    def _ready_file(self, sync_root: Path, round_id: int) -> Path:
        return sync_root / f".sync_ready_round_{round_id}_worker_{self.worker_id}.txt"

    def _round_done_file(self, sync_root: Path, round_id: int) -> Path:
        return sync_root / f".sync_round_done_{round_id}.txt"

    def _worker_done_file(self, sync_root: Path) -> Path:
        return sync_root / f".sync_worker_done_{self.worker_id}.txt"

    def train_cbv(self, data_loader: TrainDataLoader, buffer: CBVRolloutBuffer):

        while len(data_loader) > 0:
            
            # simulate multiple scenarios in parallel (usually 2 scenarios)
            sampled_scenario_configs = data_loader.sampler()

            # build the env
            self.build_env(sampled_scenario_configs)

            start_time = time.time()

            ego_obs_list, CBVs_obs_list, info_list = self.env.reset(sampled_scenario_configs)

            # start loop
            CBV_episode_reward = []
            while not self.env.all_scenario_done():
                # get action from agent policy and scenario policy (assume using one batch)
                ego_actions_dict = self.ego_policy.get_action(ego_obs_list, info_list, deterministic=False)
                CBVs_actions_dict = self.cbv_policy.get_action(CBVs_obs_list, info_list, deterministic=False)

                # apply action to env and get obs
                data_dict = self.env.step(ego_actions_dict, CBVs_actions_dict, ego_obs_list, CBVs_obs_list, info_list)

                # store to the replay buffer
                buffer.store(data_dict)

                # for transition
                info_list = data_dict['transition_info']
                ego_obs_list = data_dict['ego_transition_obs']
                CBVs_obs_list = data_dict['CBVs_transition_obs']

                scenario_reward = np.concatenate([np.array(list(CBVs_reward.values())) for CBVs_reward in data_dict['CBVs_reward']])
                CBV_episode_reward.append(np.mean(scenario_reward)) if scenario_reward.size != 0 else None

            self.logger.log_route_info(sampled_scenario_configs, np.sum(CBV_episode_reward))
            self.logger.log(f'>> buffer length: {buffer.buffer_pos}')
            self.logger.log(f'>> Scenario Progress: [{data_loader.index}/{data_loader.total}] Time: {time.time() - start_time:.2f}s', 'yellow')
            
            # end up environment
            self.env.clean_up()
            # tick to ensure that all destroy commands are executed
            self.world.tick()
            self.logger.log('>> Finish Cleaning', 'yellow')

            # train cbv
            self.cbv_policy.log_episode_reward(np.sum(CBV_episode_reward), episode=data_loader.index)
            self.cbv_policy.train(data_loader.index) if buffer.buffer_full else None

            # save checkpoints
            if data_loader.index % self.save_freq == 0 or len(data_loader) == 0:
                self.cbv_policy.save_model(data_loader.index)

            self._check_and_maybe_restart(data_loader)
            
            self.logger.log('>> ' + '-' * 40)
        
        self.cbv_policy.finish()

    def eval(self, data_loader: EvalDataLoader):
        
        while len(data_loader) > 0:
            # sample scenarios
            sampled_scenario_configs = data_loader.sampler()

            # build the env
            self.build_env(sampled_scenario_configs)
            
            start_time = time.time()
            
            ego_obs_list, CBVs_obs_list, info_list = self.env.reset(sampled_scenario_configs)

            while not self.env.all_scenario_done():
                # get action from agent policy and scenario policy (assume using one batch)
                ego_actions_dict = self.ego_policy.get_action(ego_obs_list, info_list, deterministic=True)
                CBVs_actions_dict = self.cbv_policy.get_action(CBVs_obs_list, info_list, deterministic=True)

                # apply action to env and get obs
                data_dict = self.env.step(ego_actions_dict, CBVs_actions_dict, ego_obs_list, CBVs_obs_list, info_list)

                # for transition
                info_list = data_dict['transition_info']
                ego_obs_list = data_dict['ego_transition_obs']
                CBVs_obs_list = data_dict['CBVs_transition_obs']
            
            # Save the progress and write the route statistics
            self.statistics_manager.save_progress(data_loader.index, data_loader.total)
            self.statistics_manager.write_statistics()

            # clean up all things
            self.logger.log(">> All scenarios are completed. Cleaning up all actors")
            self.logger.log(f'>> Scenario Evaluation Progress: [{data_loader.index}/{data_loader.total}] Time: {time.time() - start_time:.2f}s', 'yellow')

            self.env.clean_up()
            # tick to ensure that all destroy commands are executed
            self.world.tick()
            self.logger.log('>> Finish Cleaning', 'yellow')

            # save video
            if self.need_video_render:
                self.logger.video_render.save_video(self.current_map)

            self._check_and_maybe_restart(data_loader)
            
            self.logger.log('>> ' + '-' * 40)

        # save global statistics
        self.statistics_manager.compute_global_statistics()
        self.statistics_manager.validate_and_write_statistics()
        self.logger.log(">> Finishing all the evaluation, saving the statistics", color='yellow')

    def collect_data(self, data_loader: TrainDataLoader, buffer: EgoRolloutBuffer):
        sync_root = self._sync_root(buffer)
        sync_root.mkdir(parents=True, exist_ok=True)
        sync_round = self._infer_sync_round(sync_root)
        self._worker_done_file(sync_root).unlink(missing_ok=True)
        done_effective_round = sync_round
        self.logger.log(f">> Collector sync starts from round {sync_round}", color='yellow')

        while len(data_loader) > 0:
            # simulate multiple scenarios in parallel (usually 2 scenarios)
            sampled_scenario_configs = data_loader.sampler()

            # build the env
            self.build_env(sampled_scenario_configs)

            start_time = time.time()

            ego_obs_list, CBVs_obs_list, info_list = self.env.reset(sampled_scenario_configs)

            # start loop
            ego_episode_reward = []
            while not self.env.all_scenario_done():
                # get action from agent policy and scenario policy (assume using one batch)
                ego_actions_dict = self.ego_policy.get_action(ego_obs_list, info_list, deterministic=False)
                CBVs_actions_dict = self.cbv_policy.get_action(CBVs_obs_list, info_list, deterministic=False)

                # apply action to env and get obs
                data_dict = self.env.step(ego_actions_dict, CBVs_actions_dict, ego_obs_list, CBVs_obs_list, info_list)

                # store to the replay buffer
                buffer.store(data_dict)

                # for transition
                info_list = data_dict['transition_info']
                ego_obs_list = data_dict['ego_transition_obs']
                CBVs_obs_list = data_dict['CBVs_transition_obs']

                step_monitor_rewards = [info['ego_monitor_reward'] for info in data_dict['next_info']]
                ego_episode_reward.append(np.mean(step_monitor_rewards))

            self.logger.log_route_info(sampled_scenario_configs, np.sum(ego_episode_reward))
            self.logger.log(f'>> buffer length: {buffer.buffer_pos}')
            self.logger.log(f'>> Scenario Progress: [{data_loader.index}/{data_loader.total}] Time: {time.time() - start_time:.2f}s', 'yellow')
            
            # end up environment
            self.env.clean_up()
            # tick to ensure that all destroy commands are executed
            self.world.tick()
            self.logger.log('>> Finish Cleaning', 'yellow')
            
            # log ego reward
            self.ego_policy.log_episode_reward(np.sum(ego_episode_reward), episode=data_loader.index)

            # freeze the buffer data if full, or freeze tail data when no scenarios remain.
            if buffer.buffer_pos > 0 and (buffer.buffer_full or len(data_loader) == 0):
                collected_version = self.ego_policy.get_policy_version()
                file_path = buffer.freeze(self.worker_id, data_loader.index, self.data_path)
                self.logger.log(f'>> Saved collected data to {file_path}', 'yellow')

                ready_file = self._ready_file(sync_root, sync_round)
                snapshot_path = Path(file_path).resolve()
                ready_file.write_text(f"{snapshot_path}\n{collected_version}\n", encoding='utf-8')
                self.logger.log(
                    f">> Worker {self.worker_id} ready at round {sync_round} with policy v{collected_version}",
                    color='yellow',
                )
                final_buffer = len(data_loader) == 0
                if not final_buffer:
                    done_file = self._round_done_file(sync_root, sync_round)
                    while not done_file.exists():
                        time.sleep(1.0)

                    target_version = int(done_file.read_text(encoding='utf-8').strip())
                    while self.ego_policy.get_policy_version() < target_version:
                        self.ego_policy.refresh_checkpoint_by_iteration(target_version)
                        if self.ego_policy.get_policy_version() < target_version:
                            time.sleep(1.0)
                    self.logger.log(
                        f">> Worker {self.worker_id} enters round {sync_round + 1}, refreshed to trainer release v{target_version}",
                        color='green',
                    )

                    sync_round += 1
                    done_effective_round = sync_round
                else:
                    done_effective_round = sync_round + 1
                    self.logger.log(
                        f">> Worker {self.worker_id} published final round {sync_round} and will exit without waiting.",
                        color='yellow',
                    )
                buffer.reset_buffer()

            # save video
            if self.need_video_render:
                self.logger.video_render.save_video(self.current_map)

            self._check_and_maybe_restart(data_loader)
            
            self.logger.log('>> ' + '-' * 40)

        self._worker_done_file(sync_root).write_text(f"{done_effective_round}\n", encoding='utf-8')
        self.logger.log(
            f">> Worker {self.worker_id} marked done (effective from round {done_effective_round}).",
            color='yellow',
        )
        self.ego_policy.finish()

    def run(self):
        # get scenario data of different maps, and cluster config according to the town
        config_by_map, total_routes = ScenarioDataParser.scenario_parse(self.config, self.logger, self.mode_seed)
        # init statistics manager
        self.statistics_manager = StatisticsManager(self.logger.output_dir) if self.mode == 'eval' else None
        # init render
        self.logger.init_video_render(self.env_params) if self.need_video_render else None
        # init episode counter
        self.run_episode_counter = 0

        # run with different modes
        if self.mode == 'eval':
            # build eval data loader
            data_loader = EvalDataLoader(config_by_map, self.num_scenario, self.logger)
            # evaluation resume
            self.eval_resume(data_loader)  
            # load the model
            self.ego_policy.load_model(self.ego_ckpt_resume)
            self.cbv_policy.load_model(self.cbv_ckpt_resume)
            self.cbv_recog_policy.load_model()
            self.ego_policy.set_mode('eval')
            self.cbv_policy.set_mode('eval')
            self.cbv_recog_policy.set_mode('eval')
            # start evaluation
            self.eval(data_loader)

        elif self.mode == 'train_cbv':
            # cbv data loader
            data_loader = TrainDataLoader(config_by_map, self.num_scenario, self.logger)
            # train cbv resume scenario
            self.train_cbv_resume(self.cbv_policy, data_loader)
            # cbv buffer
            buffer = CBVRolloutBuffer(self.mode, self.cbv_config, self.logger)
            self.cbv_policy.set_buffer(buffer, total_routes)
            # load model
            self.ego_policy.load_model(self.ego_ckpt_resume)
            self.cbv_recog_policy.load_model()
            self.ego_policy.set_mode('eval')
            self.cbv_policy.set_mode('train')
            self.cbv_recog_policy.set_mode('train')
            # start training the CBV
            self.train_cbv(data_loader, buffer)

        elif self.mode == 'collect_data':
            # collect data loader
            data_loader = TrainDataLoader(config_by_map, self.num_scenario, self.logger)
            # collect data resume scenario
            self.collect_data_resume(self.ego_policy, data_loader)
            # build ego buffer
            buffer = EgoRolloutBuffer(self.mode, self.ego_config, self.logger)
            self.ego_policy.set_buffer(buffer, total_routes)
            # load model
            self.ego_policy.set_mode('eval')
            self.cbv_policy.load_model()
            self.cbv_policy.set_mode('eval')
            self.cbv_recog_policy.load_model()
            self.cbv_recog_policy.set_mode('eval')
            # start collecting the dataset
            self.collect_data(data_loader, buffer)
        else:
            raise NotImplementedError(f"Unsupported mode: {self.mode}.")

    def build_env(self, sampled_configs: List[RouteScenarioConfiguration]):
        sampled_maps = {config.town for config in sampled_configs if config.town is not None}
        assert len(sampled_maps) == 1, 'Maps across sampled configs should be the same'
        sampled_map = sampled_maps.pop()
        # set the traffic flow related seed
        self._set_traffic_random_seed(sampled_configs)

        if self.current_map != sampled_map:
            self.current_map = sampled_map  # record the current running map name
            self._init_world(self.current_map)

            # create scenarios within the vectorized wrapper
            self.env = VectorWrapper(
                self.env_params,
                self.statistics_manager,
                self.config,
                self.world,
                self.ego_policy,
                self.cbv_policy,
                self.cbv_recog_policy,
                self.logger,
            )
            self.logger.log(">> Finish scenario initialization")

    def eval_resume(self, data_loader: EvalDataLoader):
        if self.resume:
            resume = data_loader.validate_and_resume()
        else:
            resume = False

        if resume:
            self.logger.log(f'>> Evaluating from {data_loader.index}', color='yellow')
            self.statistics_manager.add_file_records()
        else:
            self.logger.log('>> Evaluating from scratch', color='yellow')
            self.statistics_manager.clear_records()
        
        self.statistics_manager.save_progress(data_loader.index, data_loader.total)
        self.statistics_manager.write_statistics()

    def train_cbv_resume(self, policy, data_loader: TrainDataLoader):
        # load policy model
        policy.load_model(self.resume)
        continue_episode = policy.continue_episode
        # use the continue episode to resume data loader
        data_loader.validate_and_resume(continue_episode, self.resume)

    def collect_data_resume(self, policy, data_loader: TrainDataLoader):
        # load policy model
        policy.load_model(self.resume)
        # collect data doesn't need to record the continue episode
        continue_episode = None
        data_loader.validate_and_resume(continue_episode, self.resume)

    def _set_traffic_random_seed(self, sampled_configs: List[RouteScenarioConfiguration]):
        sampled_index = sampled_configs[0].index
        # the traffic random seed related to the sampled config index, the mode
        traffic_random_seed = MODE_SEED[self.mode] + sampled_index
        CarlaDataProvider.set_traffic_random_seed(traffic_random_seed)

    def close(self):
        # save the rest video data of the error running
        if self.need_video_render:
            self.logger.video_render.save_video(self.current_map)
        # close the unfinished env
        if self.env:
            # set small timeout to quickly clean up
            self.client.set_timeout(1.0)
            self.env.clean_up()
