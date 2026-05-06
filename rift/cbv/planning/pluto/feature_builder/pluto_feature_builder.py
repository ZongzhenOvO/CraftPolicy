#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : pluto_feature_builder.py
@Date    : 2024/10/18
'''
import warnings
from typing import List, Set

import carla
import numpy as np
from nuplan_plugin.actor_state.tracked_objects_types import TrackedObjectType
from nuplan_plugin.maps.maps_datatypes import (
    SemanticMapLayer,
    TrafficLightStatusType,
)

from shapely import LineString, Point

from rift.cbv.planning.pluto.utils.kinematic_bicycle_model import KinematicBicycleModel
from rift.util.nuplan_map_utils import CarlaMap
from rift.util.nuplan_state_utils import CarlaAgentState
from rift.gym_carla.utils.common import get_agent_action
from rift.scenario.carla_data_provider import CarlaDataProvider
from rift.cbv.planning.route_planner.route_planner import CBVRoutePlanner
from .pluto_feature import PlutoFeature
from .common import rotate_round_z_axis, rotate_round_z_axis_numpy


class PlutoFeatureBuilder():
    def __init__(self, config, route_planner, mode):
        self.config = config
        self.mode = mode
        self.obs_config = self.config['obs']
        self.max_agent = self.obs_config['max_agent']
        self.radius = self.obs_config['radius']
        self.history_horizon = self.obs_config['history_horizon']
        self.frame_rate = CarlaDataProvider.get_frame_rate()
        self.history_samples = int(self.history_horizon * self.frame_rate)
        self.hist_cur_samples = self.history_samples + 1
        
        # whether to build the agent target for future prediction training
        build_agent_target = self.obs_config.get('build_agent_target', False)
        self.build_agent_target = build_agent_target and self.mode == 'train_cbv'
        if self.build_agent_target:
            self.future_samples = self.obs_config.get('future_samples', 0)
            self.kinematic_bicycle_model = KinematicBicycleModel(time_step=1.0 / self.frame_rate)

        self.map_api: CarlaMap = CarlaDataProvider.get_map_api()
        self.sample_points = self.map_api.map_sample_points
        self.lane_speed_limit_mps = self.map_api.speed_limit_mps

        self.route_planner: CBVRoutePlanner = route_planner

        self.interested_objects_types = [
            TrackedObjectType.EGO,
            TrackedObjectType.VEHICLE,
            TrackedObjectType.PEDESTRIAN,
            TrackedObjectType.BICYCLE,
        ]
        self.static_objects_types = [
            TrackedObjectType.CZONE_SIGN,
            TrackedObjectType.BARRIER,
            TrackedObjectType.TRAFFIC_CONE,
            TrackedObjectType.GENERIC_OBJECT,
        ]
        self.polygon_types = [
            SemanticMapLayer.LANE,
            SemanticMapLayer.LANE_CONNECTOR,
            SemanticMapLayer.CROSSWALK,
        ]

    def build_feature(self, center, center_nearby_agents, mode: str = None):
        """
        Build the features for the pluto model.
        """
        data = {}
        # center agent history states
        history_states = list(CarlaDataProvider.get_history_state(center))[-self.hist_cur_samples:]
        current_state = history_states[-1]
        
        # current features
        data["current_state"] = self.process_current_agent_state(current_state)
        
        # agent features
        data["agent"] = {}
        center_features = self.get_center_agent_features(history_states)
        center_agent_features, agent_future_features = self.get_agent_features(center_nearby_agents)
        for k in center_agent_features.keys():
            data["agent"][k] = np.concatenate(
                [center_features[k][None, ...], center_agent_features[k]], axis=0
            )
        # update the other agents future features if necessary
        data["agent"].update(agent_future_features)

        # static objects features
        data["static_objects"] = self.get_static_objects_features()

        # update the global waypoints route
        reference_lines, route_elements, route_ids, interaction_wp = self.route_planner.build_reference_line(center, current_state, self.radius)

        # map features
        data["map"] = self.get_map_features(
            query_xy=Point(current_state.center.x, current_state.center.y),
            road_ids=set(route_ids['road_ids']),
        )
        
        # reference line features
        data["reference_line"] = self.get_reference_line_features(
            reference_lines=reference_lines,
        )

        return {
            "PlutoFeature": PlutoFeature.normalize(data, radius=self.radius),
            "route_ids": route_ids,
            "reference_lines": reference_lines,
            "route_elements": route_elements,
            "interaction_wp": interaction_wp
        }

    @staticmethod
    def process_current_agent_state(current_state: CarlaAgentState):
        """
        Args:
            current_state: the current state of the agent
        Returns:
            a numpy array of the current agent state under local coordinate
        """
        state = np.zeros(7, dtype=np.float32)
        state[0:2] = current_state.rear_axle.array
        state[2] = current_state.rear_axle.heading
        state[3] = current_state.dynamic_car_state.rear_axle_velocity_2d.x
        state[4] = current_state.dynamic_car_state.rear_axle_acceleration_2d.x
        state[5] = current_state.tire_steering_angle
        state[6] = current_state.dynamic_car_state.angular_velocity

        return state

    def get_center_agent_features(self, history_states: List[CarlaAgentState]):
        """
        Args:
            history_states: the history states of the center agent
        Returns:
            a dictionary of the center agent features
        """
        T = len(history_states)

        position = np.zeros((T, 2), dtype=np.float32)
        heading = np.zeros(T, dtype=np.float32)
        velocity = np.zeros((T, 2), dtype=np.float32)
        acceleration = np.zeros((T, 2), dtype=np.float32)
        shape = np.zeros((T, 2), dtype=np.float32)
        valid_mask = np.ones(T, dtype=np.bool_)

        for t, state in enumerate(history_states):
            position[t] = state.rear_axle.array
            heading[t] = state.rear_axle.heading
            velocity[t] = rotate_round_z_axis(
                state.dynamic_car_state.rear_axle_velocity_2d.array,
                -state.rear_axle.heading,
            )  # local to global
            acceleration[t] = rotate_round_z_axis(
                state.dynamic_car_state.rear_axle_acceleration_2d.array,
                -state.rear_axle.heading,
            )  # local to global
            shape[t] = np.array([state.car_footprint.width, state.car_footprint.length])  # width and length

        category = np.array(
            self.interested_objects_types.index(TrackedObjectType.EGO), dtype=np.int8
        )

        return {
            "position": position,
            "heading": heading,
            "velocity": velocity,
            "acceleration": acceleration,
            "shape": shape,
            "category": category,
            "valid_mask": valid_mask,
        }

    def get_agent_features(self,
        center_nearby_agents: List[carla.Vehicle],
    ):
        """ Args:
            center_nearby_agents: the nearby agents of the center agent
        Returns:
            a dictionary of the agent features, a list of the agent ids, and a list of the agent polygons
        """
        # get the agent history and future states (only several nearby agents)
        agents_temporal_states = self.get_agents_temporal_states(center_nearby_agents[: self.max_agent])

        agents_hist_cur_states = agents_temporal_states["hist_states"]  # [N, T, 8]

        position = agents_hist_cur_states[:, :, :2]  # [N, T, 2]
        heading = agents_hist_cur_states[:, :, 2]    # [N, T]
        velocity = agents_hist_cur_states[:, :, 3:5] # [N, T, 2]
        shape = agents_hist_cur_states[:, :, 5:7]    # [N, T, 2]
        category = agents_temporal_states["hist_category"]       # [N]
        valid_mask = agents_temporal_states["hist_valid_mask"]   # [N, T]

        # future state of the agent
        if self.build_agent_target:
            agents_future_states = agents_temporal_states["future_states"]  # [N, T_f + 1, 5]

            target_position = agents_future_states[:, :, :2]  # [N, T_f + 1, 2]
            target_heading = agents_future_states[:, :, 2]    # [N, T_f + 1]
            target_velocity = agents_future_states[:, :, 3:5] # [N, T_f + 1, 2]
            target_valid_mask = agents_temporal_states["future_valid_mask"]  # [N, T_f]

        agent_features = {
            "position": position,
            "heading": heading,
            "velocity": velocity,
            "shape": shape,
            "category": category,
            "valid_mask": valid_mask,
        }

        agent_future_features = {
            "target_position": target_position,
            "target_heading": target_heading,
            "target_velocity": target_velocity,
            "target_valid_mask": target_valid_mask,
        } if self.build_agent_target else {}

        return agent_features, agent_future_features

    def get_static_objects_features(self):
        """ Args:
            current_state: the current state of the agent
        Returns:
            a dictionary of the static objects features
        """
        # currently don't have any static objects
        static_objects = np.zeros((0, 6), dtype=np.float32)
        valid_mask = np.zeros(0, dtype=np.bool_)
        return {
            "position": static_objects[:, :2],
            "heading": static_objects[:, 2],
            "shape": static_objects[:, 3:5],
            "category": static_objects[:, -1],
            "valid_mask": valid_mask,
        }

    def get_map_features(self, query_xy: Point, road_ids: Set):
        """
        Args:
            query_xy: the query point in the map
            road_ids: the road ids in the route
        Returns:
            a dictionary of the map features"""
        # get all the map object
        map_objects = self.map_api.query_proximal_map_data(query_xy, self.radius)
        lane_objects = (
            map_objects[SemanticMapLayer.LANE]
            + map_objects[SemanticMapLayer.LANE_CONNECTOR]
        )
        crosswalk_objects = map_objects[SemanticMapLayer.CROSSWALK]

        object_ids = {obj.token_id: idx for idx, obj in enumerate(lane_objects + crosswalk_objects)}
        object_types = (
            [SemanticMapLayer.LANE] * len(map_objects[SemanticMapLayer.LANE])
            + [SemanticMapLayer.LANE_CONNECTOR]
            * len(map_objects[SemanticMapLayer.LANE_CONNECTOR])
            + [SemanticMapLayer.CROSSWALK]
            * len(map_objects[SemanticMapLayer.CROSSWALK])
        )
        # the number of the objects is M (changeable), sample points usually 20 (fixed)
        M, P = len(lane_objects) + len(crosswalk_objects), self.sample_points
        point_position = np.zeros((M, 3, P, 2), dtype=np.float32)
        point_vector = np.zeros((M, 3, P, 2), dtype=np.float32)
        point_side = np.zeros((M, 3), dtype=np.int8)
        point_orientation = np.zeros((M, 3, P), dtype=np.float32)
        polygon_center = np.zeros((M, 3), dtype=np.float32)
        polygon_position = np.zeros((M, 2), dtype=np.float32)
        polygon_orientation = np.zeros(M, dtype=np.float32)
        polygon_type = np.zeros(M, dtype=np.int8)
        polygon_on_route = np.zeros(M, dtype=np.bool_)
        polygon_tl_status = np.zeros(M, dtype=np.int8)
        polygon_speed_limit = np.zeros(M, dtype=np.float32)
        polygon_has_speed_limit = np.zeros(M, dtype=np.bool_)
        polygon_road_block_id = np.zeros(M, dtype=np.int32)

        for lane in lane_objects:
            idx = object_ids[lane.token_id]
            # for each lane, resample the center lane with predefined sample points (20)
            centerline = lane.centerline
            edges = lane.edges

            point_vector[idx] = edges[:, 1:] - edges[:, :-1]
            point_position[idx] = edges[:, :-1]
            point_orientation[idx] = np.arctan2(
                point_vector[idx, :, :, 1], point_vector[idx, :, :, 0]
            )
            point_side[idx] = np.arange(3)

            polygon_center[idx] = np.concatenate(
                [
                    centerline[int(self.sample_points / 2)],
                    [point_orientation[idx, 0, int(self.sample_points / 2)]],
                ],
                axis=-1,
            )
            polygon_position[idx] = centerline[0]
            polygon_orientation[idx] = point_orientation[idx, 0, 0]
            polygon_type[idx] = self.polygon_types.index(object_types[idx])
            polygon_on_route[idx] = int(lane.road_id) in road_ids  # whether the current map object are in the glabal route's road id set
            polygon_tl_status[idx] = TrafficLightStatusType.GREEN  # assume all the traffic light is Green
            polygon_has_speed_limit[idx] = self.lane_speed_limit_mps is not None
            polygon_speed_limit[idx] = self.lane_speed_limit_mps
            polygon_road_block_id[idx] = int(lane.road_id)

        for crosswalk in crosswalk_objects:
            idx = object_ids[crosswalk.token_id]
            edges = crosswalk.edges
            point_vector[idx] = edges[:, 1:] - edges[:, :-1]
            point_position[idx] = edges[:, :-1]
            point_orientation[idx] = np.arctan2(
                point_vector[idx, :, :, 1], point_vector[idx, :, :, 0]
            )
            point_side[idx] = np.arange(3)
            polygon_center[idx] = np.concatenate(
                [
                    edges[0, int(self.sample_points / 2)],
                    [point_orientation[idx, 0, int(self.sample_points / 2)]],
                ],
                axis=-1,
            )
            polygon_position[idx] = edges[0, 0]
            polygon_orientation[idx] = point_orientation[idx, 0, 0]
            polygon_type[idx] = self.polygon_types.index(object_types[idx])
            polygon_on_route[idx] = False
            polygon_tl_status[idx] = TrafficLightStatusType.UNKNOWN
            polygon_has_speed_limit[idx] = False

        map_features = {
            "point_position": point_position,
            "point_vector": point_vector,
            "point_orientation": point_orientation,
            "point_side": point_side,
            "polygon_center": polygon_center,
            "polygon_position": polygon_position,
            "polygon_orientation": polygon_orientation,
            "polygon_type": polygon_type,
            "polygon_on_route": polygon_on_route,
            "polygon_tl_status": polygon_tl_status,
            "polygon_has_speed_limit": polygon_has_speed_limit,
            "polygon_speed_limit": polygon_speed_limit,
            "polygon_road_block_id": polygon_road_block_id,
        }
        return map_features

    def get_reference_line_features(self, reference_lines: List):
        """
        Args:
            center_features: the features of the center agent
            reference_lines: the reference lines of the route
        Returns:
            a dictionary of the reference line features
        """
        n_points = int(self.radius)
        position = np.zeros((len(reference_lines), n_points, 2), dtype=np.float32)
        vector = np.zeros((len(reference_lines), n_points, 2), dtype=np.float32)
        orientation = np.zeros((len(reference_lines), n_points), dtype=np.float32)
        valid_mask = np.zeros((len(reference_lines), n_points), dtype=np.bool_)

        for i, line in enumerate(reference_lines):
            subsample = line[::4][: n_points + 1]
            n_valid = len(subsample)
            position[i, : n_valid - 1] = subsample[:-1, :2]
            vector[i, : n_valid - 1] = np.diff(subsample[:, :2], axis=0)
            orientation[i, : n_valid - 1] = subsample[:-1, 2]
            valid_mask[i, : n_valid - 1] = True

        return {
            "position": position,
            "vector": vector,
            "orientation": orientation,
            "valid_mask": valid_mask,
        }

    def get_agents_temporal_states(self, center_nearby_agents: List[carla.Vehicle]):
        """
        Args:
            center_nearby_agents: the nearby agents of the center agent
        Returns:
            agent_hist_cur_states: a numpy array of the history and current states of the agents
            agents_future_states: a numpy array of the future states of the agents
        """
        agents = center_nearby_agents[: self.max_agent]
        N, T = len(agents), self.hist_cur_samples

        agents_hist_cur_states = np.empty((N, T, 8), dtype=np.float32)
        agents_category = np.empty((N,), dtype=np.int8)
        agents_cur_states = []

        for i, agent in enumerate(agents):
            agent_hist_cur_states: List[CarlaAgentState] = list(CarlaDataProvider.get_history_state(agent))
            # append the history and current states of the agent
            for t, state in enumerate(agent_hist_cur_states[-self.hist_cur_samples:]):
                # add the specific agent info of specific time state
                agents_hist_cur_states[i, t, :2] = state.agent_state.center.array     # global coordinate
                agents_hist_cur_states[i, t, 2] = state.agent_state.center.heading    # global coordinate
                agents_hist_cur_states[i, t, 3:5] = state.agent_state.velocity.array  # global coordinate
                agents_hist_cur_states[i, t, 5:7] = (state.agent_state.box.width, state.agent_state.box.length)
            
            cur_state = agent_hist_cur_states[-1]
            agents_cur_states.append(cur_state)
            agents_category[i] = self.interested_objects_types.index(
                cur_state.agent_state.tracked_object_type
            )

        agents_temporal_states = {
            "hist_states": agents_hist_cur_states,
            "hist_category": agents_category, 
            "hist_valid_mask": np.ones((N, T), dtype=np.bool_),
        }

        if self.build_agent_target:
            T_f = self.future_samples
            # Current state arrays for *all* N agents
            locs     = np.empty((N, 2), dtype=np.float32)   # x, y global coordinate
            headings = np.empty(N,      dtype=np.float32)   # heading global coordinate
            speeds   = np.empty(N,      dtype=np.float32)   # speed global coordinate
            actions  = np.empty((N, 3), dtype=np.float32)   # steer, throttle, brake

            for i,  ag in enumerate(agents):
                last_state   = agents_cur_states[i].agent_state
                locs[i]      = last_state.center.array  # global
                headings[i]  = last_state.center.heading  # global
                speeds[i]    = np.linalg.norm(last_state.velocity.array)  # global
                actions[i]   = np.array(get_agent_action(ag), dtype=np.float32)

            # Buffer to hold N × (T_f + 1) × 5 future states
            agents_future_states = np.empty((N, T_f + 1, 5), dtype=np.float32)
            # step-0 = *current* state
            vx0 = speeds * np.cos(headings)
            vy0 = speeds * np.sin(headings)
            agents_future_states[:, 0, :] = np.column_stack([locs, headings, vx0, vy0])  # global coordinate

            # Recursive rollout: only T_f python steps (vectorised over N)
            for t in range(1, T_f + 1):
                locs, headings, speeds = self.kinematic_bicycle_model.forecast_ego_vehicle(locs, headings, speeds, actions)
                vx = speeds * np.cos(headings)
                vy = speeds * np.sin(headings)
                agents_future_states[:, t, :] = np.column_stack([locs, headings, vx, vy])  # global coordinate

            agents_temporal_states.update({
                "future_states": agents_future_states,
                "future_valid_mask": np.ones((N, T_f), dtype=np.bool_),
            })

        return agents_temporal_states
    