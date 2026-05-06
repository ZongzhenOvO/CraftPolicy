#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : scenario_manager.py
@Date    : 2023/10/4
"""
import time
import carla
import py_trees
from typing import List
from datetime import datetime

from rift.scenario.scenario_manager.scenarioatomics.atomic_criteria import EmergencyActorNearbyTest, FrontOccTest, RouteCompletionTest, RunningRedLightTest, RunningStopTest
from rift.util.nuplan_state_utils import CarlaAgentState
from rift.gym_carla.utils.common import store_agent_state
from rift.scenario.scenario_manager.predefined_scenario.route_scenario import RouteScenarioDef
from rift.scenario.carla_data_provider import CarlaDataProvider
from rift.util.critical_metrics import get_all_critical_metrics
from rift.scenario.tools.route_scenario_configuration import RouteScenarioConfiguration
from rift.scenario.tools.timer import GameTime
from rift.scenario.statistics_manager import StatisticsManager, TRAFFIC_SIGNS_SCENARIOS
from rift.scenario.tools.traffic_events import TrafficEventType
from rift.util.logger import Logger


COLLISION_TYPE = {TrafficEventType.COLLISION_STATIC, TrafficEventType.COLLISION_VEHICLE, TrafficEventType.COLLISION_PEDESTRIAN}


def get_weather_id(weather_conditions):
    from xml.etree import ElementTree as ET
    tree = ET.parse('rift/scenario/route/weather.xml')
    root = tree.getroot()
    def conditions_match(weather, conditions):
        for (key, value) in weather:
            if key == 'route_percentage' : continue
            if str(getattr(conditions, key))!= value:
                return False
        return True
    for case in root.findall('case'):
        weather = case[0].items()
        if conditions_match(weather, weather_conditions):
            return case.items()[0][1]
    return None


class ScenarioManagerDef(object):
    """
        Dynamic version scenario manager class. This class holds all functionality
        required to initialize, trigger, update and stop a scenario.
    """

    def __init__(self, env_params, statistics_manager: StatisticsManager, logger: Logger):
        self.env_params = env_params
        self.logger = logger
        self.running = False
        self.save_eval_result = env_params['save_eval_result']
        self.eval_live_log_interval = env_params['eval_live_log_interval']

        self.statistics_manager = statistics_manager

        self._reset()

    def _reset(self):
        self.map = CarlaDataProvider.get_map()
        self.route_scenario = None
        self.ego_vehicle = None
        self.ego_status = {
            'collide': False,
            'route_deviation': False,
            'blocked': False,
            'run_red_light': False,
            'run_stop_sign': False,
            'in_stop_zone': False,
            'in_red_light_zone': False,
            'route_completed': False,
            'emergency': False,
            'front_occ': False,
        }
        self._criterion_event_cursor = {}
        self._tick_counter = 0

        self.running = False
        self._timestamp_last_run = 0.0

        self.scenario_duration_system = 0.0
        self.scenario_duration_game = 0.0
        self.start_system_time = 0.0
        self.start_game_time = 0.0
        self.end_system_time = 0.0
        self.end_game_time = 0.0

        self.running_record = []

        GameTime.restart()

    def clean_up(self):
        if self.route_scenario is not None:
            self.route_scenario.clean_up()
            self.route_scenario = None  # important!! call the __del__ function of RouteScenario

    def _handle_traffic_event(self, event):
        event_type = event.get_type()
        EVENT_HANDLER = {
            TrafficEventType.COLLISION_STATIC:        ('collide', '>> Ego collide'),
            TrafficEventType.COLLISION_VEHICLE:       ('collide', '>> Ego collide'),
            TrafficEventType.COLLISION_PEDESTRIAN:    ('collide', '>> Ego collide'),
            TrafficEventType.ROUTE_DEVIATION:         ('route_deviation', '>> Ego off road'),
            TrafficEventType.VEHICLE_BLOCKED:         ('blocked', '>> Ego blocked'),
            TrafficEventType.TRAFFIC_LIGHT_INFRACTION:('run_red_light', '>> Ego run red light'),
            TrafficEventType.STOP_INFRACTION:         ('run_stop_sign', '>> Ego run stop sign'),
        }
        if event_type in EVENT_HANDLER:
            status_key, log_msg = EVENT_HANDLER[event_type]
            self.ego_status[status_key] = True
            # self.logger.log(log_msg, color='yellow')

    def update_ego_status(self):
        for node in self.route_scenario.get_criteria():
            if isinstance(node, RunningStopTest):
                self.ego_status['in_stop_zone'] = node.in_stop_zone()
                # None  : outside zone
                # True  : inside zone, violation-required (need stop / red light)
                # False : inside zone, compliant (stop completed / non-red)
            if isinstance(node, RunningRedLightTest):
                self.ego_status['in_red_light_zone'] = node.in_red_light_zone()
                # None  : outside zone
                # True  : inside zone, violation-required (need stop / red light)
                # False : inside zone, compliant (stop completed / non-red)
            if isinstance(node, RouteCompletionTest):
                self.ego_status['route_completed'] = node.route_completed()
            if isinstance(node, EmergencyActorNearbyTest):
                self.ego_status['emergency'] = node.emergency_nearby()
            if isinstance(node, FrontOccTest):
                self.ego_status['front_occ'] = node.get_front_occ()

            node_id = id(node)
            start_idx = self._criterion_event_cursor.get(node_id, 0)
            new_events = node.events[start_idx:]
            for event in new_events:
                self._handle_traffic_event(event)
            # Advance by exactly what we processed to avoid missing events
            # that may be appended asynchronously during iteration.
            self._criterion_event_cursor[node_id] = start_idx + len(new_events)

    def load_scenario(self, scenario, config: RouteScenarioConfiguration):
        self._reset()
        self.route_scenario: RouteScenarioDef = scenario  # the RouteScenario

        if self.statistics_manager:
            self.prepare_statistic(config)
            self.statistics_manager.set_scenario(scenario)

        self.scenario_tree: py_trees.composites.Parallel = scenario.scenario_tree
        self.ego_vehicle = scenario.ego_vehicle

    def prepare_statistic(self,config: RouteScenarioConfiguration):

        route_name = f"{config.name}_rep{config.repetition_index}"
        scenario_name = next(
            (cfg.type for cfg in config.scenario_configs),
            "NoScenario"
        )
        town_name = str(config.town)
        weather_id = get_weather_id(config.weather[0][1])
        currentDateAndTime = datetime.now()
        currentTime = currentDateAndTime.strftime("%m_%d_%H_%M_%S")
        save_name = f"{route_name}_{town_name}_{scenario_name}_{weather_id}_{currentTime}"

        self.route_index = config.index  # the unique route_index of the route scenario
        self.statistics_manager.create_route_data(route_name, scenario_name, weather_id, save_name, town_name, config.index)

    def prepare_traffic_signs_statistics(self):
        # bench2drive only have on scenario per route
        configs = self.route_scenario.raw_scenario_configs

        if not isinstance(configs, list) or len(configs) == 0:
            return

        scenario_type = configs[0].type
        if scenario_type in TRAFFIC_SIGNS_SCENARIOS:
            junction_completion = self._compute_junction_completion()
            if junction_completion is not None:
                self.statistics_manager.set_junction_completion(self.route_index, junction_completion)

    def build_scenarios_loop(self):
        """
        Keep periodically trying to start the scenarios that are close to the ego vehicle
        Additionally, do the same for the spawned vehicles
        """
        with CarlaDataProvider.spawn_context(self.ego_vehicle.id, 'SAs'):
            # build the scenarios and spawn the parked vehicles, marked as scenario actors (SAs)
            self.route_scenario.build_scenarios(self.ego_vehicle)
            self.route_scenario.spawn_parked_vehicles(self.ego_vehicle)

    def init_scenario(self):
        self.running = True
        self.start_system_time = time.time()
        self.start_game_time = GameTime.get_time()
        
        # first run scenario loop
        self.build_scenarios_loop()

        # store all actor state
        store_agent_state(self.ego_vehicle)

        if self.statistics_manager:
            self.prepare_traffic_signs_statistics()

    def register_statistics(self, entry_status="Started", crash_message=""):
        """
        Computes and saves the route statistics
        """
        self.logger.log(">> Registering the route statistics", color='yellow')
        self.statistics_manager.save_entry_status(entry_status)
        self.statistics_manager.compute_route_statistics(
            self.route_index,
            self.scenario_duration_system,
            self.scenario_duration_game,
            crash_message,
            save_eval_result=self.save_eval_result,
        )

    def tick_scenario(self, CBVs_collision):
        self._tick_counter += 1
        # tick the scenario tree to update the running status
        with CarlaDataProvider.spawn_context(self.ego_vehicle.id, 'SAs'):
            # will create new actor or destory actors
            self.scenario_tree.tick_once()

        # # for tree debugging
        # print("\n")
        # py_trees.display.print_ascii_tree(self.scenario_tree, show_status=True)
        # sys.stdout.flush()

        # store all actor state
        store_agent_state(self.ego_vehicle)

        # update the status of the scenario manager
        if self.scenario_tree.status != py_trees.common.Status.RUNNING:
            self.running = False
        
        # update ego status
        self.update_ego_status()

        self.compute_duration_time()

        if self.statistics_manager:
            # Keep route-level scores.
            self.statistics_manager.compute_route_statistics(
                self.route_index,  # the unique route index of the route scenario
                self.scenario_duration_system,
                self.scenario_duration_game,
                failure_message="",
                save_eval_result=self.save_eval_result,
            )
            CBVs_data, ego_data = self.compute_live_statistics(CBVs_collision)
            write_debug_log = (self._tick_counter % self.eval_live_log_interval == 0) or (not self.running)
            self.statistics_manager.write_live_results(
                self.route_index,  # the unique route index of the route scenario
                ego_data=ego_data,
                CBVs_data=CBVs_data,
                save_eval_result=self.save_eval_result,
                write_debug_log=write_debug_log,
            )
        
        return self.ego_status

    def update_actions(self, timestamp, ego_action, cbv_actions):
        if self._timestamp_last_run < timestamp.elapsed_seconds and self.running:
            self._timestamp_last_run = timestamp.elapsed_seconds

            # update ego action and cbv action
            self.route_scenario.update_actions(ego_action, cbv_actions)

            # run scenario loop
            self.build_scenarios_loop()

    def stepwise_clean(self):
        """
        Predefined scenarios stepwise clean up
        """
        # Flush scenario actors that are pending destruction
        CarlaDataProvider.flush_pending_destroy()

    def compute_duration_time(self):
        """
        Computes system and game duration times
        """
        self.end_system_time = time.time()
        self.end_game_time = GameTime.get_time()
        
        self.scenario_duration_system = self.end_system_time - self.start_system_time
        self.scenario_duration_game = self.end_game_time - self.start_game_time

    def _compute_junction_completion(self):
        """Estimate junction completion ratio along the current route (used for traffic sign ability)."""
        waypoints = self.route_scenario.global_route_waypoints

        total_points = len(waypoints)
        first_junction_index = None
        for idx, wp in enumerate(waypoints, start=1):
            if wp.is_junction:
                first_junction_index = idx
                break

        if first_junction_index is None or total_points == 0:
            return None

        junction_completion = float(first_junction_index + 8) / float(total_points)
        return min(junction_completion, 1.0)

    def compute_live_statistics(self, CBVs_collision):
        """
        Computes the scenario metrics
        """
        # Aggregate data for output
        CBVs_data = {
            'speed': [],
            'acc': [],
            'jerk': [],
            'total_game_time': 0.0,
            'off_road_game_time': 0.0,
            'uncomfortable_game_time': 0.0,
            'target_speed': [],
            'delta_speed': [],
            'total_progress': 0.0,
            'collision_count': 0,
            'new_cbv_count': 0,
            'reach_goal_count': 0,
        }
        
        ego_control = (
            py_trees.blackboard.Blackboard().get("AV_control")
            or carla.VehicleControl(0.0, 0.0, 1.0)
        )
        ego_loc = CarlaDataProvider.get_location(self.ego_vehicle)
        ego_speed = CarlaDataProvider.get_velocity(self.ego_vehicle)

        ego_data = {
            'speed': ego_speed,
            'control': ego_control,
            'location': ego_loc,
        }

        if self.save_eval_result:
            # only save critical metrics when required
            ego_state = CarlaDataProvider.get_current_state(self.ego_vehicle)
            ego_nearby_agent_states: List[CarlaAgentState] = []
            for agent in CarlaDataProvider.get_ego_nearby_agents(self.ego_vehicle.id):
                ego_nearby_agent_states.append(CarlaDataProvider.get_current_state(agent))

            ego_critical_metrics = get_all_critical_metrics(ego_state, ego_nearby_agent_states)
            ego_data.update(ego_critical_metrics)

        return CBVs_data, ego_data
