#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : route_scenario.py
@Date    : 2023/10/4
"""
import glob
import importlib
import inspect
import os
import sys
import traceback
from typing import Dict
import py_trees
import carla

from rift.cbv.recognition.base_cbv import BaseCBVRecog
from rift.scenario.scenario_manager.scenarioatomics.atomic_behaviors import Idle, ScenarioTriggerer, WaitForever
from rift.scenario.scenario_manager.scenarioatomics.atomic_trigger_conditions import InTimeToArrivalToLocation, WaitForBlackboardVariable
from rift.scenario.scenario_manager.scenarioatomics.atomic_criteria import ActorBlockedTest, FrontOccTest, OutsideRouteLanesTest
from rift.scenario.scenarios_definitions.background_activity import BackgroundBehavior
from rift.scenario.tools.exception import ScenarioSetError
from rift.scenario.tools.lights_sim import RouteLightsBehavior
from rift.scenario.tools.route_parser import DIST_THRESHOLD, RouteParser
from rift.scenario.tools.scenario_configuration import ActorConfigurationData
from rift.scenario.tools.timer import RouteTimeoutBehavior, TimeOut
from rift.scenario.carla_data_provider import CarlaDataProvider

from rift.scenario.tools.route_manipulation import interpolate_trajectory
from rift.gym_carla.action.cbv_action import CBVAction
from rift.gym_carla.action.ego_action import EgoAction
from rift.scenario.tools.route_scenario_configuration import RouteScenarioConfiguration
from rift.scenario.tools.scenario_utils import (
    convert_transform_to_location
)
from rift.scenario.scenario_manager.scenarioatomics.atomic_criteria import (
    Criterion,
    CollisionTest,
    EmergencyActorNearbyTest,
    InRouteTest,
    RouteCompletionTest,
    RunningRedLightTest,
    RunningStopTest,
)

import rift.scenario.tools.parked_vehicles as parked_vehicles
from rift.scenario.tools.weather_sim import RouteWeatherBehavior



class RouteScenarioDef():
    """
        Implementation of a RouteScenario, i.e. a scenario that consists of driving along a pre-defined route,
        along which several smaller scenarios are triggered
    """

    INIT_THRESHOLD = 500 # Runtime initialization trigger distance to ego (m)
    PARKED_VEHICLES_INIT_THRESHOLD = INIT_THRESHOLD - 50 # Runtime initialization trigger distance to parked vehicles (m)
    SCENARIO_ACTOR_BUFFER = 8.0  # Minimum distance (m) from scenario actors when spawning BVs
    PARKING_SLOT_BUFFER = 5.0  # Keep background actors away from parking slots

    def __init__(
        self,
        world,
        config: RouteScenarioConfiguration,
        env_id: int,
        env_params: Dict,
        cbv_recog_policy: BaseCBVRecog,
        EgoAction: EgoAction,
        CBVAction: CBVAction,
        logger
    ):
        self.world = world
        self.logger = logger
        self.config = config
        self.env_id = env_id
        self.mode = env_params['mode']
        self.map = CarlaDataProvider.get_map()

        # Action
        self.EgoAction = EgoAction

        # create the route and ego's position (the start point of the route)
        self.route, self.ego_vehicle, self.gps_route = self._update_route_and_ego()
        self.global_route_waypoints, self.global_route_info = self._global_route_to_waypoints()

        # scenario related
        self.scenario_triggerer = None
        self.behavior_node = None # behavior node created by _create_behavior()
        self.criteria_node = None # criteria node created by _create_test_criteria()
        self.all_scenario_classes = None
        self.ego_data = None
        self.background_behavior = None
        self.route_mode = bool(config.route)
        self.list_scenarios = []
        self.occupied_parking_locations = []
        self.available_parking_locations = []

        self.raw_scenario_configs = config.scenario_configs
        scenario_configurations = self._filter_scenarios(self.raw_scenario_configs)
        self.scenario_configurations = scenario_configurations
        self.missing_scenario_configurations = scenario_configurations.copy()
        # get the parking slots occupied by other scenarios
        self._parked_ids = []
        self._get_parking_slots()

        # set init weather
        self._initialize_environment(world)
        
        # create the scenario tree
        self.scenario_tree = py_trees.composites.Parallel(config.name, policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)

        # create behavior tree
        self.behavior_tree = py_trees.composites.Sequence()
        trigger_behavior = self._setup_scenario_trigger(config)
        if trigger_behavior:
            self.behavior_tree.add_child(trigger_behavior)

        scenario_behavior = self._create_behavior()
        self.behavior_tree.add_child(scenario_behavior)
        self.behavior_tree.name = scenario_behavior.name

        end_behavior = self._setup_scenario_end(config)
        if end_behavior:
            self.behavior_tree.add_child(end_behavior)

        # Create the lights behavior
        lights = self._create_lights_behavior()
        if lights:
            self.scenario_tree.add_child(lights)

        # Create the weather behavior
        weather = self._create_weather_behavior()
        if weather:
            self.scenario_tree.add_child(weather)

         # And then add it to the main tree
        self.scenario_tree.add_child(self.behavior_tree)

        # create the criteria tree
        self.criteria_tree = self._create_test_criteria()

        self.scenario_tree.add_child(self.criteria_tree)

        # Create the timeout behavior
        self.timeout_node = self._create_timeout_behavior()
        if self.timeout_node:
            self.scenario_tree.add_child(self.timeout_node)
        
        self.scenario_tree.setup(timeout=1)

    def _filter_scenarios(self, scenario_configs):
        """
        Given a list of scenarios, filters out does that don't make sense to be triggered,
        as they are either too far from the route or don't fit with the route shape

        Parameters:
        - scenario_configs: list of ScenarioConfiguration
        """
        new_scenarios_config = []
        for scenario_number, scenario_config in enumerate(scenario_configs):
            trigger_point = scenario_config.trigger_points[0]
            if not RouteParser.is_scenario_at_route(trigger_point, self.route):
                print("WARNING: Ignoring scenario '{}' as it is too far from the route".format(scenario_config.name))
                continue

            scenario_config.route_var_name = "ScenarioRouteNumber{}".format(scenario_number)
            new_scenarios_config.append(scenario_config)

        return new_scenarios_config

    def _global_route_to_waypoints(self):
        waypoints_list = []
        waypoints_info = []
        for node in self.route:
            loc = node[0].location
            waypoint = self.map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            waypoints_list.append(waypoint)
            waypoints_info.append((waypoint.is_junction, waypoint.junction_id, waypoint.transform.location))
        return waypoints_list, waypoints_info

    def _update_route_and_ego(self):
        ego_vehicle = None
        route = None
        gps_route = None

        gps_route, route = interpolate_trajectory(self.config.keypoints)
        ego_vehicle = self._spawn_ego_vehicle(route[0][0])

        CarlaDataProvider.set_ego_vehicle_route(ego_vehicle, convert_transform_to_location(route), self.env_id)

        # Timeout of a scenario in seconds
        self.timeout = self._estimate_route_timeout(route)

        return route, ego_vehicle, gps_route

    def _estimate_route_timeout(self, route):
        route_length = 0.0  # in meters
        min_length = 100.0
        SECONDS_GIVEN_PER_METERS = 0.4
        MAX_TIMEOUT = 300.0  # seconds (early stop for long routes--lb2 validate)

        if len(route) == 1:
            return int(SECONDS_GIVEN_PER_METERS * min_length)

        prev_point = route[0][0]
        for current_point, _ in route[1:]:
            dist = current_point.location.distance(prev_point.location)
            route_length += dist
            prev_point = current_point
        
        estimated_timeout = int(min(SECONDS_GIVEN_PER_METERS * route_length, MAX_TIMEOUT))

        return estimated_timeout

    def _spawn_ego_vehicle(self, elevate_transform, autopilot=False):
        elevate_transform.location.z += 0.2

        ego_vehicle = CarlaDataProvider.request_new_actor(
            'vehicle.lincoln.mkz_2017',
            elevate_transform,
            rolename='hero', 
            autopilot=autopilot
        )
        self.world.tick()

        return ego_vehicle

    def _get_parking_slots(self, max_distance=100, route_step=10):
        """Spawn parked vehicles."""

        def is_close(slot_location):
            for i in range(0, len(self.route), route_step):
                route_transform = self.route[i][0]
                if route_transform.location.distance(slot_location) < max_distance:
                    return True
            return False

        min_x, min_y = float('inf'), float('inf')
        max_x, max_y = float('-inf'), float('-inf')
        for route_transform, _ in self.route:
            min_x = min(min_x, route_transform.location.x - max_distance)
            min_y = min(min_y, route_transform.location.y - max_distance)
            max_x = max(max_x, route_transform.location.x + max_distance)
            max_y = max(max_y, route_transform.location.y + max_distance)

        # Occupied parking locations
        occupied_parking_locations = []
        for scenario in self.list_scenarios:
            occupied_parking_locations.extend(scenario.get_parking_slots())

        available_parking_locations = []
        map_name = self.map.name.split('/')[-1]
        available_parking_locations = getattr(parked_vehicles, map_name, [])

        # Exclude parking slots that are too far from the route
        filtered_slots = []
        for slot in available_parking_locations:
            slot_transform = carla.Transform(
                location=carla.Location(slot["location"][0], slot["location"][1], slot["location"][2]),
                rotation=carla.Rotation(slot["rotation"][0], slot["rotation"][1], slot["rotation"][2])
            )

            in_area = (min_x < slot_transform.location.x < max_x) and (min_y < slot_transform.location.y < max_y)
            close_to_route = is_close(slot_transform.location)
            if in_area and close_to_route:
                filtered_slots.append(slot)

        self.available_parking_locations = filtered_slots

    def _collect_reserved_spawn_zones(self):
        reserved_zones = []

        for scenario_config in self.scenario_configurations:
            for trigger in scenario_config.trigger_points:
                reserved_zones.append((trigger.location, self.SCENARIO_ACTOR_BUFFER))
            for actor in getattr(scenario_config, "other_actors", []):
                reserved_zones.append((actor.transform.location, self.SCENARIO_ACTOR_BUFFER))

        for occupied_slot in self.occupied_parking_locations:
            reserved_zones.append((occupied_slot, self.PARKING_SLOT_BUFFER))

        for slot in self.available_parking_locations:
            slot_location = carla.Location(slot["location"][0], slot["location"][1], slot["location"][2])
            reserved_zones.append((slot_location, self.PARKING_SLOT_BUFFER))

        return reserved_zones

    def spawn_parked_vehicles(self, ego_vehicle, max_scenario_distance=10):
        """Spawn parked vehicles."""
        def is_close(slot_location, ego_location):
            return slot_location.distance(ego_location) < self.PARKED_VEHICLES_INIT_THRESHOLD
        def is_free(slot_location):
            for occupied_slot in self.occupied_parking_locations:
                if slot_location.distance(occupied_slot) < max_scenario_distance:
                    return False
            return True

        new_parked_vehicles = []

        ego_location = CarlaDataProvider.get_location(ego_vehicle)
        if ego_location is None:
            return

        updated_slots = []
        slots_to_spawn = []
        for slot in self.available_parking_locations:
            slot_transform = carla.Transform(
                location=carla.Location(slot["location"][0], slot["location"][1], slot["location"][2]),
                rotation=carla.Rotation(slot["rotation"][0], slot["rotation"][1], slot["rotation"][2])
            )

            # Add all vehicles that are close to the ego and in a free space
            if is_close(slot_transform.location, ego_location) and is_free(slot_transform.location):
                mesh_bp = CarlaDataProvider.get_blueprint_library().filter("static.prop.mesh")[0]
                mesh_bp.set_attribute("mesh_path", slot["mesh"])
                mesh_bp.set_attribute("scale", "0.9")
                new_parked_vehicles.append(carla.command.SpawnActor(mesh_bp, slot_transform))
                slots_to_spawn.append(slot)
            else:
                updated_slots.append(slot)

        self.available_parking_locations = updated_slots

        # Add the actors to _parked_ids
        if not new_parked_vehicles:
            return

        failed_slots = []
        for slot, response in zip(slots_to_spawn, CarlaDataProvider.get_client().apply_batch_sync(new_parked_vehicles)):
            if not response.error:
                self._parked_ids.append(response.actor_id)
            else:
                failed_slots.append(slot)

        # Allow retrying failed spawns later
        if failed_slots:
            self.available_parking_locations.extend(failed_slots)

    def get_all_scenario_classes(self):
        """
        Searches through the 'scenarios' folder for all the Python classes
        """
        # Path of all scenario at "scenarios_definitions" folder
        scenarios_list = glob.glob("rift/scenario/scenarios_definitions/*.py")

        all_scenario_classes = {}

        for scenario_file in scenarios_list:

            # Get their module
            module_name = os.path.basename(scenario_file).split('.')[0]
            sys.path.insert(0, os.path.dirname(scenario_file))
            scenario_module = importlib.import_module(module_name)

            # And their members of type class
            for member in inspect.getmembers(scenario_module, inspect.isclass):
                # TODO: Filter out any class that isn't a child of BasicScenario
                all_scenario_classes[member[0]] = member[1]

        return all_scenario_classes

    def build_scenarios(self, ego_vehicle, debug=False):
        """
        Initializes the class of all the scenarios that will be present in the route.
        If a class fails to be initialized, a warning is printed but the route execution isn't stopped
        """
        new_scenarios = []

        if self.all_scenario_classes is None:
            self.all_scenario_classes = self.get_all_scenario_classes()
        if self.ego_data is None:
            self.ego_data = ActorConfigurationData(ego_vehicle.type_id, ego_vehicle.get_transform(), 'hero')

        # Part 1. Check all scenarios that haven't been initialized, starting them if close enough to the ego vehicle
        pending_configs = list(self.missing_scenario_configurations)
        configs_to_remove = []

        for scenario_config in pending_configs:
            scenario_config.ego_vehicles = [self.ego_data]
            scenario_config.route = self.route

            try:
                scenario_class = self.all_scenario_classes[scenario_config.type]
                trigger_location = scenario_config.trigger_points[0].location

                ego_location = CarlaDataProvider.get_location(ego_vehicle)
                if ego_location is None:
                    continue

                # Only init scenarios that are close to ego
                if trigger_location.distance(ego_location) < self.INIT_THRESHOLD:
                    scenario_instance = scenario_class(self.world, [ego_vehicle], scenario_config, timeout=self.timeout)

                    # Add new scenarios to list
                    self.list_scenarios.append(scenario_instance)
                    new_scenarios.append(scenario_instance)
                    configs_to_remove.append(scenario_config)

                    self.occupied_parking_locations.extend(scenario_instance.get_parking_slots())

            except ScenarioSetError as e:
                # To handle InterurbanActorFlow / InterurbanAdvancedActorFlow scenario error
                print(f">> Skipping scenario '{scenario_config.name}': unmet scenario constraints ({e})")
                configs_to_remove.append(scenario_config)

            except Exception as e:
                print(f">> Skipping scenario '{scenario_config.name}' due to setup error: {e}")
                if debug:
                    print(f"\n{traceback.format_exc()}")
                configs_to_remove.append(scenario_config)

        if configs_to_remove:
            self.missing_scenario_configurations = [
                cfg for cfg in self.missing_scenario_configurations if cfg not in configs_to_remove
            ]

        # Part 2. Add their behavior onto the route's behavior tree
        for scenario in new_scenarios:

            # Add behavior
            if scenario.behavior_tree is not None:
                self.behavior_node.add_child(scenario.behavior_tree)
                self.scenario_triggerer.add_blackboard(
                    [scenario.config.route_var_name, scenario.config.trigger_points[0].location]
                )

            # Add the criteria criteria
            scenario_criteria = scenario.get_criteria()
            if len(scenario_criteria) == 0:
                continue

            self.criteria_node.add_child(
                self._create_criterion_tree(scenario, scenario_criteria)
            )

    def _initialize_environment(self, world):
        """
        Set the weather
        """
        # Set the appropriate weather conditions
        world.set_weather(self.config.weather[0][1])

    def _create_weather_behavior(self):
        """
        Create the weather behavior
        """
        if len(self.config.weather) == 1:
            return  # Just set the weather at the beginning and done
        return RouteWeatherBehavior(self.ego_vehicle, self.route, self.config.weather)

    def _create_lights_behavior(self):
        """
        Create the street lights behavior
        """
        return RouteLightsBehavior(self.ego_vehicle, 100)

    def _create_criterion_tree(self, scenario, criteria):
        """
        We can make use of the blackboard variables used by the behaviors themselves,
        as we already have an atomic that handles their (de)activation.
        The criteria will wait until that variable is active (the scenario has started),
        and will automatically stop when it deactivates (as the scenario has finished)
        """
        scenario_name = scenario.name
        var_name = scenario.config.route_var_name
        check_name = "WaitForBlackboardVariable: {}".format(var_name)

        criteria_tree = py_trees.composites.Sequence(name=scenario_name)
        criteria_tree.add_child(WaitForBlackboardVariable(var_name, True, False, name=check_name))

        scenario_criteria = py_trees.composites.Parallel(name=scenario_name,
                                                policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        for criterion in criteria:
            scenario_criteria.add_child(criterion)
        scenario_criteria.add_child(WaitForBlackboardVariable(var_name, False, None, name=check_name))

        criteria_tree.add_child(scenario_criteria)
        criteria_tree.add_child(Idle())  # Avoid the indiviual criteria stopping the simulation
        return criteria_tree

    def update_actions(self, ego_action, cbv_actions):
        # update ego action
        reverse, throttle, steer, brake = self.EgoAction.convert_action(ego_action, allow_reverse=False)
        carla_ego_action = carla.VehicleControl(reverse=reverse, throttle=float(throttle), steer=float(steer), brake=float(brake))
        self.ego_vehicle.apply_control(carla_ego_action)  # apply action of the ego vehicle on the next tick

        # add the ego control and the cbv control
        py_trees.blackboard.Blackboard().set("AV_control", carla_ego_action, overwrite=True)

    def _create_behavior(self):
        """
        Creates a parallel behavior that runs all of the scenarios part of the route.
        These subbehaviors have had a trigger condition added so that they wait until
        the agent is close to their trigger point before activating.
        """
        scenario_trigger_distance = DIST_THRESHOLD  # Max trigger distance between route and scenario

        behavior = py_trees.composites.Parallel(name="Route Behavior",
                                                policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)

        self.behavior_node = behavior
        blackboard_list = []

        # Add the behavior that manages the scenario trigger conditions
        scenario_triggerer = ScenarioTriggerer(
            self.ego_vehicle, self.route, blackboard_list, scenario_trigger_distance)
        behavior.add_child(scenario_triggerer)  # Tick the ScenarioTriggerer before the scenarios

        # # Add the Background Activity
        with CarlaDataProvider.spawn_context(self.ego_vehicle.id, 'BVs'):
            self.background_behavior = BackgroundBehavior(self.ego_vehicle, self.route, name="BackgroundActivity")
            behavior.add_child(self.background_behavior)

        # register var
        self.scenario_triggerer = scenario_triggerer

        return behavior

    def _create_test_criteria(self):
        criteria = py_trees.composites.Parallel(name="Criteria",
                                                policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)

        self.criteria_node = criteria

        # the criteria needed both in training and evaluating
        criteria.add_child(RouteCompletionTest(self.ego_vehicle, route=self.route))
        criteria.add_child(OutsideRouteLanesTest(self.ego_vehicle, route=self.route))
        criteria.add_child(InRouteTest(self.ego_vehicle, route=self.route, offroad_max=20, terminate_on_failure=True))

        if self.mode == 'eval':
            # not terminate on running red light
            criteria.add_child(RunningRedLightTest(self.ego_vehicle, terminate_on_failure=False))
            # not terminate on running stop sign
            criteria.add_child(RunningStopTest(self.ego_vehicle, terminate_on_failure=False, waypoint_threshold=6.0))
            # terminate on collision and ignore collisions when ego is stationary
            criteria.add_child(CollisionTest(self.ego_vehicle, terminate_on_failure=True, ignore_zero_speed=False))
            # terminate if ego is blocked for more than 10 seconds (accelerate killing)
            criteria.add_child(ActorBlockedTest(self.ego_vehicle, min_speed=0.1, max_time=10.0, terminate_on_failure=True))
        else:
            # not terminate on running red light
            criteria.add_child(RunningRedLightTest(self.ego_vehicle, terminate_on_failure=False))
            # not terminate on running stop sign
            criteria.add_child(RunningStopTest(self.ego_vehicle, terminate_on_failure=False, waypoint_threshold=4.0))
            # terminate on collision and ignore collisions when ego is stationary
            criteria.add_child(CollisionTest(self.ego_vehicle, terminate_on_failure=True, ignore_zero_speed=False))
            # terminate if ego is blocked for more than 5 seconds (accelerate killing)
            criteria.add_child(ActorBlockedTest(self.ego_vehicle, min_speed=0.1, max_time=5.0, terminate_on_failure=True))
            # monitor emergency actors around ego
            criteria.add_child(EmergencyActorNearbyTest(self.ego_vehicle))
            # monitor front occ around ego
            criteria.add_child(FrontOccTest(self.ego_vehicle))
        return criteria
    
    def _create_timeout_behavior(self):
        """
        Create the timeout behavior
        """
        return RouteTimeoutBehavior(self.ego_vehicle, self.route, min_timeout=self.timeout)
    
    def get_criteria(self):
        """
        Return the list of test criteria, including all the leaf nodes.
        Some criteria might have trigger conditions, which have to be filtered out.
        """
        criteria = []
        if not self.criteria_tree:
            return criteria

        criteria_nodes = self._extract_nodes_from_tree(self.criteria_tree)
        for criterion in criteria_nodes:
            if isinstance(criterion, Criterion):
                criteria.append(criterion)

        return criteria

    def _setup_scenario_trigger(self, config):
        """
        This function creates a trigger maneuver, that has to be finished before the real scenario starts.
        This implementation focuses on the first available ego vehicle.

        The function can be overloaded by a user implementation inside the user-defined scenario class.
        """
        if config.trigger_points and config.trigger_points[0]:
            start_location = config.trigger_points[0].location
        else:
            return None

        # Scenario is not part of a route, wait for the ego to move
        if not self.route_mode or config.route_var_name is None:
            return InTimeToArrivalToLocation(self.ego_vehicle, 2.0, start_location)

        # Scenario is part of a route.
        check_name = "WaitForBlackboardVariable: {}".format(config.route_var_name)
        return WaitForBlackboardVariable(config.route_var_name, True, False, name=check_name)

    def _setup_scenario_end(self, config):
        """
        This function adds and additional behavior to the scenario, which is triggered
        after it has ended. The Blackboard variable is set to False to indicate the scenario has ended.
        The function can be overloaded by a user implementation inside the user-defined scenario class.
        """
        if not self.route_mode or config.route_var_name is None:
            return None

        # Scenario is part of a route.
        end_sequence = py_trees.composites.Sequence()
        name = "Reset Blackboard Variable: {} ".format(config.route_var_name)
        end_sequence.add_child(py_trees.blackboard.SetBlackboardVariable(name, config.route_var_name, False))
        end_sequence.add_child(WaitForever())  # scenario can't stop the route

        return end_sequence

    def _extract_nodes_from_tree(self, tree):  # pylint: disable=no-self-use
        """
        Returns the list of all nodes from the given tree
        """
        node_list = [tree]
        more_nodes_exist = True
        while more_nodes_exist:
            more_nodes_exist = False
            for node in node_list:
                if node.children:
                    node_list.remove(node)
                    more_nodes_exist = True
                    for child in node.children:
                        node_list.append(child)

        if len(node_list) == 1 and isinstance(node_list[0], py_trees.composites.Parallel):
            return []

        return node_list

    def clean_up(self):
        node_list = self._extract_nodes_from_tree(self.scenario_tree)

        # Set status to INVALID
        for node in node_list:
            node.terminate(py_trees.common.Status.INVALID)


