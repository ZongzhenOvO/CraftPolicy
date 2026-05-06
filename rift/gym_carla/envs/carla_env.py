#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : carla_env.py
@Date    : 2023/10/4
"""
import weakref
import numpy as np
import gym
import carla

from rift.cbv.planning.base_policy import CBVBasePolicy
from rift.cbv.recognition.base_cbv import BaseCBVRecog
from rift.ego.base_policy import EgoBasePolicy
from rift.gym_carla.action import ACTION_TYPE
from rift.gym_carla.action.cbv_action import CBVAction
from rift.gym_carla.action.ego_action import EgoAction
from rift.gym_carla.done.cbv_done import CBVDone
from rift.gym_carla.done.ego_done import EgoDone
from rift.gym_carla.observation import OBSERVATION_LIST
from rift.gym_carla.reward.ego.ego_reward import EgoMonitorReward

from rift.gym_carla.utils.common import get_nearby_agents, get_ego_min_dis
from rift.scenario.scenario_manager import ROUTE_SCENARIO_REGISTRY, SCENARIO_MANAGER_REGISTRY
from rift.scenario.carla_data_provider import CarlaDataProvider
from rift.gym_carla.visualization.visualize import draw_trajectory
from rift.scenario.tools.route_scenario_configuration import RouteScenarioConfiguration
from rift.util.logger import Logger


class CarlaEnv(gym.Env):
    """ 
        An OpenAI-gym style interface for CARLA simulator. 
    """

    def __init__(self, 
        env_params,
        statistics_manager,
        world,
        ego_policy: EgoBasePolicy,
        cbv_policy: CBVBasePolicy,
        cbv_recog_policy: BaseCBVRecog, 
        logger: Logger
    ):
        assert world is not None, "the world passed into CarlaEnv is None"
        self.config = None
        self.world = world
        self.logger = logger

        # Record the time of total steps and resetting steps
        self.total_step = 0
        self.env_id = None
        self.ego_vehicle = None
        self.env_params = env_params
        self.ego_policy_type = env_params['ego_policy_type']
        self.cbv_policy_type = env_params['cbv_policy_type']
        self.mode = env_params['mode']
        self.frame_rate = env_params['frame_rate']
        self.search_radius = env_params['search_radius']
        self.collect_extra_data = env_params['collect_extra_data']
        self.need_video_render = env_params['need_video_render']
        self.camera_sensor = None
        self.bev_sensor = None
        self.ego_status = {}
        self.CBVs_collision_sensor = {}
        self.CBVs_collision = {}

        self.CBVs = {}
        self.gps_route = None
        self.route = None

        # for CBV
        self.cbv_policy = cbv_policy
        self.cbv_recog_policy = cbv_recog_policy
        
        self.ego_policy = ego_policy
        self.statistics_manager = statistics_manager

        # scenario manager
        self.scenario_manager = SCENARIO_MANAGER_REGISTRY[self.cbv_policy_type](env_params, self.statistics_manager, self.logger)

        # for actions
        self.EgoAction: EgoAction = ACTION_TYPE['ego_action'](env_params['acc_range'], env_params['steer_range'], policy_type=self.ego_policy_type)
        self.CBVAction: CBVAction = ACTION_TYPE['cbv_action'](env_params['acc_range'], env_params['steer_range'], policy_type=self.cbv_policy_type)
        
        # for observations
        self.EgoObs = OBSERVATION_LIST[env_params['ego_obs_type']](env_params, self.ego_policy, self.scenario_manager)
        self.CBVObs = OBSERVATION_LIST[env_params['cbv_obs_type']](env_params, self.cbv_policy, self.scenario_manager)
        self.CollectEgoObs = OBSERVATION_LIST[env_params['collect_ego_obs_type']](env_params, self.ego_policy, self.scenario_manager)

        # for route planners
        self.ego_route_planner = self.EgoObs.ego_route_planner
        self.CBV_route_planner = self.CBVObs.CBV_route_planner

        # for rewards
        self.EgoReward = self.EgoObs.ego_reward
        self.CBVReward = self.CBVObs.CBV_reward
        self.EgoMonitorReward = EgoMonitorReward(self.ego_route_planner)

        # for dones
        self.EgoDone = EgoDone(self.scenario_manager, self.logger)
        self.CBVDone = CBVDone(self.scenario_manager, self.cbv_recog_policy, self.logger)
    
        # for env wrapper
        self.out_lane_thres = env_params['out_lane_thres']
        self.desired_speed = env_params['desired_speed']

        # for scenario
        self.ROOT_DIR = env_params['ROOT_DIR']
        self.warm_up_steps = env_params['warm_up_steps']
        self.img_size = env_params['img_size']

    def _create_sensors(self):
        if self.need_video_render:
            # camera sensor
            self.camera_img = np.zeros((self.img_size[0], self.img_size[1], 3), dtype=np.uint8)
            # self.camera_trans = carla.Transform(carla.Location(x=0.8, z=1.7))  # for ego view
            self.camera_trans = carla.Transform(carla.Location(x=-6.5, y=0., z=6.5),carla.Rotation(pitch=-30.0))  # for third-person view
            # self.camera_trans = carla.Transform(carla.Location(x=12., y=0., z=20.),carla.Rotation(pitch=-90.0))  # god view
            self.camera_bp = CarlaDataProvider._blueprint_library.find('sensor.camera.rgb')
            # Modify the attributes of the blueprint to set image resolution and field of view.
            self.camera_bp.set_attribute('image_size_x', str(self.img_size[0]))
            self.camera_bp.set_attribute('image_size_y', str(self.img_size[1]))
            self.camera_bp.set_attribute('fov', '120')
            # self.camera_bp.set_attribute('lens_circle_multiplier', str(3.0))
            self.camera_bp.set_attribute('lens_circle_falloff', str(0.0))
            self.camera_bp.set_attribute('motion_blur_intensity', str(0.1))
            self.camera_bp.set_attribute('motion_blur_max_distortion', str(0.1))
            # self.camera_bp.set_attribute('chromatic_aberration_intensity', str(0.5))
            # self.camera_bp.set_attribute('chromatic_aberration_offset', str(0))
            # Set the time in seconds between sensor captures
            self.camera_bp.set_attribute('sensor_tick', str(1.0 / self.frame_rate))
            # bev sensor
            self.bev_img = np.zeros((512, 512, 3), dtype=np.uint8)
            self.bev_trans = carla.Transform(carla.Location(x=0., y=0., z=60.), carla.Rotation(pitch=-90.0))
            self.bev_bp = CarlaDataProvider._blueprint_library.find('sensor.camera.rgb')
            # Modify the attributes of the blueprint to set image resolution and field of view.
            self.bev_bp.set_attribute('image_size_x', str(512))
            self.bev_bp.set_attribute('image_size_y', str(512))
            self.bev_bp.set_attribute('fov', '50')
            self.bev_bp.set_attribute('sensor_tick', str(1.0 / self.frame_rate))

    def _create_scenario(self, config: RouteScenarioConfiguration, env_id: int):
        self.logger.log(f">> Loading scenario: {config.name}")
        # create scenarios according to different types
        scenario = ROUTE_SCENARIO_REGISTRY[self.cbv_policy_type](
            world=self.world,
            config=config,
            env_id=env_id,
            env_params=self.env_params,
            cbv_recog_policy=self.cbv_recog_policy,
            EgoAction=self.EgoAction,
            CBVAction=self.CBVAction,
            logger=self.logger
        )
        # init scenario
        self.ego_vehicle = scenario.ego_vehicle
        self.scenario_manager.load_scenario(scenario, config)  # The scenario manager only controls the RouteScenario
        # init for ego controller
        self.route = self.scenario_manager.route_scenario.route  # the global route
        self.gps_route = self.scenario_manager.route_scenario.gps_route  # the global gps route
        self.global_route_waypoints = self.scenario_manager.route_scenario.global_route_waypoints
        # init for reward
        self.EgoReward.set_ego_vehicle(self.ego_vehicle)
        self.CBVReward.set_ego_vehicle(self.ego_vehicle)
        self.EgoMonitorReward.set_ego_vehicle(self.ego_vehicle)
        # init for done
        self.EgoDone.set_ego_vehicle(self.ego_vehicle)
        self.CBVDone.set_ego_vehicle(self.ego_vehicle)

    def _init_scenario(self):
        self.scenario_manager.init_scenario()

    def register_CBV_sensor(self, CBV):
        blueprint = CarlaDataProvider._blueprint_library.find('sensor.other.collision')
        collision_sensor = self.world.spawn_actor(blueprint, carla.Transform(), attach_to=CBV)

        # use weak reference to avoid memory leak
        self_weakref = weakref.ref(self)

        def count_collisions(event):
            self_strongref = self_weakref()
            if self_strongref is not None:
                self_strongref.CBVs_collision[event.actor.id] = {
                    'other_actor_id': event.other_actor.id,
                    'normal_impulse': [event.normal_impulse.x, event.normal_impulse.y, event.normal_impulse.z]
                }

        collision_sensor.listen(lambda event: count_collisions(event))
        self.CBVs_collision_sensor[CBV.id] = collision_sensor
        self.CBVs_collision[CBV.id] = None

    def CBVs_recog(self):
        # Skip CBV calculations if conditions are not met
        if (
            self.cbv_policy_type == 'rule' or self.cbv_policy_type == 'scenario' or
            len(self.CBVs) >= self.cbv_recog_policy.max_agent_num or
            self.time_step % 2 != 0 or
            self.time_step <= 25
        ):
            return

        # Select the candidate CBV
        CBVs = self.cbv_recog_policy.get_CBVs(
            self.ego_vehicle,
            set(self.CBVs.keys()),
            self.local_route_waypoints,
            self.rest_route_waypoints,
            self.env_id
        )

        for CBV in CBVs:
            assert CBV.id not in self.CBVs, 'The selected CBV should not in the existing CBV list'

            self.CBVs[CBV.id] = CBV
            CBV.set_autopilot(False, CarlaDataProvider.get_traffic_manager_port())  # prepared to be controlled
            self.register_CBV_sensor(CBV)
            CarlaDataProvider.add_CBV(self.ego_vehicle, CBV)

            # update the nearby vehicles around the CBV
            CarlaDataProvider.set_CBV_nearby_agents(self.ego_vehicle, CBV, get_nearby_agents(CBV, self.search_radius))

    def reset(self, config: RouteScenarioConfiguration, env_id: int):
        self.config = config
        self.index = f"{config.name}_rep_{config.repetition_index}"
        self.env_id = env_id

        # attach the ego_route planner and CBV route planner to the corresponding policy
        self.ego_policy.set_route_planner(self.ego_route_planner, env_id)
        self.cbv_policy.set_route_planner(self.CBV_route_planner, env_id)
        self.cbv_recog_policy.set_route_planner(self.CBV_route_planner, env_id)

        # create sensor
        self._create_sensors()

        # create RouteScenario, scenario manager, ego_vehicle etc.
        self._create_scenario(config, env_id)
        
        # initialize the scenario
        self._init_scenario()
        
        # atach sensor
        self._attach_sensor()

        # reset the route planner
        self.ego_route_planner.reset(self.ego_vehicle, self.global_route_waypoints)
        self.CBV_route_planner.reset(self.ego_vehicle, self.global_route_waypoints)
        self.local_route_waypoints, self.rest_route_waypoints = self.ego_route_planner.run_step()
        self.CBV_route_planner.run_step(self.local_route_waypoints, self.rest_route_waypoints)
        # Update time_steps
        self.time_step = 0

        # applying setting can tick the world and get data from sensors
        # removing this block will cause error: AttributeError: 'NoneType' object has no attribute 'raw_data'
        self.settings = self.world.get_settings()
        self.world.apply_settings(self.settings)

        for _ in range(self.warm_up_steps):
            self.world.tick()

        # update the info in the CarlaDataProvider
        CarlaDataProvider.on_carla_tick()

        # update agent nearby vehicles
        self._update_agent_nearby_vehicle()

        # initial scenairo tick
        self.ego_status = self.scenario_manager.tick_scenario(self.CBVs_collision)

        # init info
        info = {
            'env_id': self.env_id,  # the index of the carla env
            'route_waypoints': self.global_route_waypoints,  # the global route waypoints
            'gps_route': self.gps_route,  # the global gps route
            'route': self.route,  # the global route
        }

        # set the ego vehicle and route to the ego policy
        self.ego_policy.add_ego_and_route(self.ego_vehicle, info, config)

        # get obs
        ego_obs = self.EgoObs.get_obs(self.ego_vehicle, self.env_id)
        CBVs_obs = self.CBVObs.get_obs(self.ego_vehicle, self.env_id)

        info = self.get_info(info)

        return ego_obs, CBVs_obs, info

    def _attach_sensor(self):
        if self.need_video_render:
            self_weakref = weakref.ref(self)  # weak reference of self

            # Add camera sensor
            self.camera_sensor = self.world.spawn_actor(self.camera_bp, self.camera_trans, attach_to=self.ego_vehicle)
            self.camera_sensor.listen(lambda data, self_ref=self_weakref: get_camera_img(self_ref(), data) if self_ref() else None)
            # Add BEV sensor
            self.bev_sensor = self.world.spawn_actor(self.bev_bp, self.bev_trans, attach_to=self.ego_vehicle)
            self.bev_sensor.listen(lambda data, self_ref=self_weakref: get_bev_img(self_ref(), data) if self_ref() else None)

            def get_camera_img(ego_self, data):
                array = np.frombuffer(data.raw_data, dtype=np.dtype("uint8"))
                array = np.reshape(array, (data.height, data.width, 4))
                array = array[:, :, :3]
                array = array[:, :, ::-1]
                ego_self.camera_img = array
            
            def get_bev_img(ego_self, data):
                array = np.frombuffer(data.raw_data, dtype=np.dtype("uint8"))
                array = np.reshape(array, (data.height, data.width, 4))
                array = array[:, :, :3]
                array = array[:, :, ::-1]
                ego_self.bev_img = array

    def visualize_actors(self):
        # visualize the past trajectory of all the actor on the map
        if self.need_video_render:
            draw_trajectory(self.world, self.ego_vehicle, self.time_step)
            self.ego_route_planner.vis_route()
            self.CBV_route_planner.vis_route()

    def step_before_tick(self, ego_action, cbv_actions):
        if self.world:
            snapshot = self.world.get_snapshot()
            if snapshot:
                timestamp = snapshot.timestamp

                # update the ego and CBV action
                self.scenario_manager.update_actions(timestamp, ego_action, cbv_actions)

            else:
                self.logger.log('>> Can not get snapshot!', color='red')
                raise Exception()
        else:
            self.logger.log('>> Please specify a Carla world!', color='red')
            raise Exception()

    def step_after_tick(self):
        # route planner
        self.local_route_waypoints, self.rest_route_waypoints = self.ego_route_planner.run_step()
        self.CBV_route_planner.run_step(self.local_route_waypoints, self.rest_route_waypoints)

        # update the running status and check whether terminate or not
        self.ego_status = self.scenario_manager.tick_scenario(self.CBVs_collision)

        # data before stepwise clean up
        data = self.get_pre_data()

        # if conduct stepwise clean
        self.stepwise_clean(data)

        # recognize the updated CBV and update CBV global routes
        if self.scenario_manager.running:
            self.CBVs_recog()
            self.CBV_route_planner.update_CBV(self.rest_route_waypoints)
            # update agent nearby vehicles
            self._update_agent_nearby_vehicle()

        # data after stepwise clean up
        data = self.get_post_data(data)

        # self.visualize_actors()  # visualize the controlled bv and the waypoints in clients side after tick

        # Update time steps
        self.time_step += 1
        self.total_step += 1

        return data

    def get_pre_data(self):
        next_info = {
            'env_id': self.env_id,  # the index of the carla env
            'ego_monitor_reward': self.EgoMonitorReward.get_reward(self.local_route_waypoints, self.ego_status)
        }
        return {
            'CBVs_next_obs': self.CBVObs.get_obs(self.ego_vehicle, self.env_id),
            'CBVs_reward': self.CBVReward.get_reward(self.CBVs_collision),
            'next_info': self.get_info(next_info),
            'CBVs_terminated': self.CBVDone.terminated(self.CBVs_collision),
            'CBVs_truncated': self.CBVDone.truncated(),
            'CBVs_done': self.CBVDone.done(),
            'CBV_ids': list(self.CBVs.keys())
        }

    def get_post_data(self, data):
        # get ego training data
        data['ego_next_obs'] = self.EgoObs.get_obs(self.ego_vehicle, self.env_id)
        data['ego_reward'] = self.EgoReward.get_reward(self.local_route_waypoints, self.ego_status)
        data['ego_terminated'] = self.EgoDone.terminated()
        data['ego_truncated'] = self.EgoDone.truncated()
        data['ego_done'] = self.EgoDone.done()
        data['ego_id'] = self.ego_vehicle.id

        # get update transition data
        data['ego_transition_obs'] = self.EgoObs.get_tran_obs(self.ego_vehicle, data['ego_next_obs'])
        data['CBVs_transition_obs'] = self.CBVObs.get_tran_obs(self.ego_vehicle, data['CBVs_next_obs'])
        data['transition_info'] = self.get_info()  # info of updated CBV

        return data

    def get_info(self, info=None):
        info = info or {'env_id': self.env_id}
        # collect extra info if necessary
        if self.mode == 'collect_data' and self.collect_extra_data:
            info.update(self.get_collection_data())

        return info

    def get_collection_data(self):
        collect_data = {
            'collect_ego_obs': self.CollectEgoObs.get_obs(self.ego_vehicle, self.env_id),
            'collect_ego_min_dis': get_ego_min_dis(self.ego_vehicle, self.search_radius),
            'camera_image': self.camera_img
        }
        return collect_data

    def _update_agent_nearby_vehicle(self):
        # update ego nearby vehicles
        CarlaDataProvider.set_ego_nearby_agents(self.ego_vehicle, get_nearby_agents(self.ego_vehicle, self.search_radius))
        # update the nearby vehicles around the CBV
        for CBV in CarlaDataProvider.get_CBVs_by_ego(self.ego_vehicle.id).values():
            CarlaDataProvider.set_CBV_nearby_agents(self.ego_vehicle, CBV, get_nearby_agents(CBV, self.search_radius))

    def _remove_sensor(self):
        if self.camera_sensor is not None:
            self.camera_sensor.stop()
            self.camera_sensor.destroy()
            self.camera_sensor = None
        if self.bev_sensor is not None:
            self.bev_sensor.stop()
            self.bev_sensor.destroy()
            self.bev_sensor = None
        if self.CBVs_collision_sensor:
            # remove the collision sensor that has not been destroyed
            for sensor in self.CBVs_collision_sensor.values():
                if sensor is not None and sensor.is_alive:
                    sensor.stop()
                    sensor.destroy()
            self.CBVs_collision_sensor = {}
        self.ego_vehicle = None

    def _remove_CBV_sensor(self, CBV_id):
        sensor = self.CBVs_collision_sensor.pop(CBV_id, None)
        if sensor is not None and sensor.is_alive:
            sensor.stop()
            sensor.destroy()
            self.CBVs_collision.pop(CBV_id)

    def stepwise_clean(self, data):
        # remove the truncated CBV from the CBV list and set them free to normal bvs
        CBVs_truncated = data['CBVs_truncated']
        for CBV_id, truncated in CBVs_truncated.items():
            if truncated:
                CBV = self.CBVs.pop(CBV_id, None)
                if CBV is not None:
                    # remove the CBV collision sensor
                    self._remove_CBV_sensor(CBV_id)
                    # remove the truncated CBV from existing CBV lists
                    CBV.set_autopilot(True, CarlaDataProvider.get_traffic_manager_port())  # set the original CBV to normal bvs
                    CarlaDataProvider.pop_CBV_nearby_agents(self.ego_vehicle, CBV)
                    CarlaDataProvider.CBV_back_to_BV(self.ego_vehicle, CBV)

        # clean the terminated CBV
        CBVs_terminated = data['CBVs_terminated']
        for CBV_id, terminated in CBVs_terminated.items():
            if terminated:
                CBV = self.CBVs.pop(CBV_id, None)
                if CBV is not None:
                    # remove sensor
                    self._remove_CBV_sensor(CBV_id)
                    # remove the CBV from the CBV dict
                    CarlaDataProvider.CBV_terminate(self.ego_vehicle, CBV)
                    if CBV_id in CarlaDataProvider.get_CBVs_reach_goal_by_ego(self.ego_vehicle.id).keys():
                        # set the goal reaching CBV free
                        CBV.set_autopilot(True, CarlaDataProvider.get_traffic_manager_port())
                    else:
                        # clean the CBV from the environment
                        if CarlaDataProvider.actor_id_exists(CBV_id):
                            # Defer destruction to the unified flush to avoid duplicate removal races
                            CarlaDataProvider.enqueue_actor_destroy(CBV)
                    CarlaDataProvider.pop_CBV_nearby_agents(self.ego_vehicle, CBV)
        
        # stepwise unified clean up for scenario actors
        self.scenario_manager.stepwise_clean()

    def _reset_variables(self):
        self.CBVs = {}
        self.gps_route = None
        self.route = None
        self.global_route_waypoints = None
        self.local_route_waypoints = None
        self.CBVs_collision = {}
        self.ego_status = {}

    def clean_up(self):
        # remove temp variables
        self._reset_variables()

        # remove the sensor only when evaluating
        self._remove_sensor()

        # destroy criterion sensors on the ego vehicle
        self.scenario_manager.clean_up()
