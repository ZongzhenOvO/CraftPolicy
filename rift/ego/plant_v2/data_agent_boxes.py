#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : data_agent_boxes.py
@Date    : 2023/10/22
"""
import carla
import numpy as np

from rift.ego.plant_v2.global_config import GlobalConfig
from rift.ego.utils.transfuser_utils import get_relative_transform, normalize_angle
from rift.ego.pdm_lite.autopilot import AutoPilot

from collections import defaultdict
from rift.scenario.carla_data_provider import CarlaDataProvider


def get_entry_point():
    return 'DataAgent'


class DataAgent(AutoPilot):
    def __init__(self):
        super().__init__()

        self.config = GlobalConfig()

    def get_bounding_boxes(self, lidar=None):

        # Save all scenario-vehicles with their scenario name
        scenarios = CarlaDataProvider.get_activate_scenarios()
        scenario_vehicles = defaultdict(str)
        for name, values in scenarios:
            if values[0] is not None:
                scenario_vehicles[values[0].id] = name

        results = []

        ego_transform = self._vehicle.get_transform()
        ego_control = self._vehicle.get_control()
        ego_velocity = self._vehicle.get_velocity()
        ego_matrix = np.array(ego_transform.get_matrix())
        ego_rotation = ego_transform.rotation
        ego_extent = self._vehicle.bounding_box.extent
        ego_speed = self._get_forward_speed(transform=ego_transform, velocity=ego_velocity)
        ego_dx = np.array([ego_extent.x, ego_extent.y, ego_extent.z])
        ego_yaw = np.deg2rad(ego_rotation.yaw)
        ego_brake = ego_control.brake

        relative_yaw = 0.0
        relative_pos = get_relative_transform(ego_matrix, ego_matrix)

        # Check for possible vehicle obstacles
        # Retrieve all relevant actors
        self._actors = self._world.get_actors()
        vehicle_list = self._actors.filter('*vehicle*')

        result = {
            'class': 'ego_car',
            'extent': [ego_dx[0], ego_dx[1], ego_dx[2]],
            'position': [relative_pos[0], relative_pos[1], relative_pos[2]],
            'yaw': relative_yaw,
            'num_points': -1,
            'distance': -1,
            'speed': ego_speed,
            'brake': ego_brake,
            'id': int(self._vehicle.id),
            'matrix': ego_transform.get_matrix()
        }
        results.append(result)

        for vehicle in vehicle_list:
            #if vehicle.get_location().distance(self._vehicle.get_location()) < self.config.bb_save_radius:
            if self.in_range(ego_matrix, vehicle):
                if vehicle.id != self._vehicle.id:
                    vehicle_transform = vehicle.get_transform()
                    vehicle_rotation = vehicle_transform.rotation
                    vehicle_matrix = np.array(vehicle_transform.get_matrix())
                    vehicle_control = vehicle.get_control()
                    vehicle_velocity = vehicle.get_velocity()
                    vehicle_extent = vehicle.bounding_box.extent
                    vehicle_id = vehicle.id

                    vehicle_extent_list = [vehicle_extent.x, vehicle_extent.y, vehicle_extent.z]
                    yaw = np.deg2rad(vehicle_rotation.yaw)

                    relative_yaw = normalize_angle(yaw - ego_yaw)
                    relative_pos = get_relative_transform(ego_matrix, vehicle_matrix)
                    vehicle_speed = self._get_forward_speed(transform=vehicle_transform, velocity=vehicle_velocity)
                    vehicle_brake = vehicle_control.brake
                    vehicle_steer = vehicle_control.steer
                    vehicle_throttle = vehicle_control.throttle

                    # Computes how many LiDAR hits are on a bounding box. Used to filter invisible boxes during data loading.
                    if not lidar is None:
                        num_in_bbox_points = self.get_points_in_bbox(relative_pos, relative_yaw, vehicle_extent_list, lidar)
                    else:
                        num_in_bbox_points = -1

                    distance = np.linalg.norm(relative_pos)

                    try:
                        light_state = int(vehicle.get_light_state())
                    except:
                        light_state = 0

                    result = {
                        'class': 'car',
                        'extent': vehicle_extent_list,
                        'position': [relative_pos[0], relative_pos[1], relative_pos[2]],
                        'yaw': relative_yaw,
                        'num_points': int(num_in_bbox_points),
                        'distance': distance,
                        'speed': vehicle_speed,
                        'brake': vehicle_brake,
                        'steer': vehicle_steer,
                        'throttle': vehicle_throttle,
                        'id': int(vehicle_id),
                        'role_name': vehicle.attributes['role_name'],
                        'type_id': vehicle.type_id,
                        'matrix': vehicle_transform.get_matrix(),
                        "light_state": light_state,
                        "scenario": scenario_vehicles[vehicle.id],
                    }
                    results.append(result)

        walkers = self._actors.filter('*walker*')
        for walker in walkers:
            # if walker.get_location().distance(self._vehicle.get_location()) < self.config.bb_save_radius:
            if self.in_range(ego_matrix, walker):
                walker_transform = walker.get_transform()
                walker_velocity = walker.get_velocity()
                walker_rotation = walker.get_transform().rotation
                walker_matrix = np.array(walker_transform.get_matrix())
                walker_id = walker.id
                walker_extent = walker.bounding_box.extent
                walker_extent = [walker_extent.x, walker_extent.y, walker_extent.z]
                yaw = np.deg2rad(walker_rotation.yaw)

                relative_yaw = normalize_angle(yaw - ego_yaw)
                relative_pos = get_relative_transform(ego_matrix, walker_matrix)

                walker_speed = self._get_forward_speed(transform=walker_transform, velocity=walker_velocity)

                # Computes how many LiDAR hits are on a bounding box. Used to filter invisible boxes during data loading.
                if not lidar is None:
                    num_in_bbox_points = self.get_points_in_bbox(relative_pos, relative_yaw, walker_extent, lidar)
                else:
                    num_in_bbox_points = -1

                distance = np.linalg.norm(relative_pos)

                result = {
                    'class': 'walker',
                    'extent': walker_extent,
                    'position': [relative_pos[0], relative_pos[1], relative_pos[2]],
                    'yaw': relative_yaw,
                    'num_points': int(num_in_bbox_points),
                    'distance': distance,
                    'speed': walker_speed,
                    'id': int(walker_id),
                    'matrix': walker_transform.get_matrix()
                }
                results.append(result)

        # Note this only saves static actors, which does not include static background objects
        static_list = self._actors.filter('*static*')
        for static in static_list:
            # if static.get_location().distance(self._vehicle.get_location()) < self.config.bb_save_radius:
            if self.in_range(ego_matrix, static):
                static_transform = static.get_transform()
                static_velocity = static.get_velocity()
                static_rotation = static.get_transform().rotation
                static_matrix = np.array(static_transform.get_matrix())
                static_id = static.id
                static_extent = static.bounding_box.extent
                static_extent = [static_extent.x, static_extent.y, static_extent.z]
                yaw = np.deg2rad(static_rotation.yaw)

                relative_yaw = normalize_angle(yaw - ego_yaw)
                relative_pos = get_relative_transform(ego_matrix, static_matrix)

                static_speed = self._get_forward_speed(transform=static_transform, velocity=static_velocity)

                # Computes how many LiDAR hits are on a bounding box. Used to filter invisible boxes during data loading.
                if not lidar is None:
                    num_in_bbox_points = self.get_points_in_bbox(relative_pos, relative_yaw, static_extent, lidar)
                else:
                    num_in_bbox_points = -1

                distance = np.linalg.norm(relative_pos)

                result = {
                    'class': 'static',
                    'extent': static_extent,
                    'position': [relative_pos[0], relative_pos[1], relative_pos[2]],
                    'yaw': relative_yaw,
                    'num_points': int(num_in_bbox_points),
                    'distance': distance,
                    'speed': static_speed,
                    'id': int(static_id),
                    'matrix': static_transform.get_matrix(),
                    'type_id': static.type_id,
                    'mesh_path': static.attributes['mesh_path'] if 'mesh_path' in static.attributes else None,
                    'scale': static.attributes['scale'] if 'scale' in static.attributes else None
                }

                if result["mesh_path"] is not None and "Car/" in result["mesh_path"]:
                    result["class"] = "static_car"

                results.append(result)

        for traffic_light in self.close_traffic_lights:
            traffic_light_extent = [traffic_light[0].extent.x, traffic_light[0].extent.y, traffic_light[0].extent.z]

            traffic_light_transform = carla.Transform(traffic_light[0].location, traffic_light[0].rotation)
            traffic_light_rotation = traffic_light_transform.rotation
            traffic_light_matrix = np.array(traffic_light_transform.get_matrix())
            yaw = np.deg2rad(traffic_light_rotation.yaw)

            relative_yaw = normalize_angle(yaw - ego_yaw)
            relative_pos = get_relative_transform(ego_matrix, traffic_light_matrix)

            distance = np.linalg.norm(relative_pos)

            result = {
                'class': 'traffic_light',
                'extent': traffic_light_extent,
                'position': [relative_pos[0], relative_pos[1], relative_pos[2]],
                'yaw': relative_yaw,
                'distance': distance,
                'state': str(traffic_light[1]),
                'id': int(traffic_light[2]),
                'affects_ego': traffic_light[3],
                'matrix': traffic_light_transform.get_matrix()
            }
            results.append(result)

        for stop_sign in self.close_stop_signs:
            stop_sign_extent = [stop_sign[0].extent.x, stop_sign[0].extent.y, stop_sign[0].extent.z]

            stop_sign_transform = carla.Transform(stop_sign[0].location, stop_sign[0].rotation)
            stop_sign_rotation = stop_sign_transform.rotation
            stop_sign_matrix = np.array(stop_sign_transform.get_matrix())
            yaw = np.deg2rad(stop_sign_rotation.yaw)

            relative_yaw = normalize_angle(yaw - ego_yaw)
            relative_pos = get_relative_transform(ego_matrix, stop_sign_matrix)

            distance = np.linalg.norm(relative_pos)

            result = {
                'class': 'stop_sign',
                'extent': stop_sign_extent,
                'position': [relative_pos[0], relative_pos[1], relative_pos[2]],
                'yaw': relative_yaw,
                'distance': distance,
                'id': int(stop_sign[1]),
                'affects_ego': stop_sign[2],
                'matrix': stop_sign_transform.get_matrix()
            }
            results.append(result)

        return results

    def in_range(self, ego_matrix, vehicle):
        vehicle_transform = vehicle.get_transform()
        vehicle_matrix = np.array(vehicle_transform.get_matrix())

        rel_pos = get_relative_transform(ego_matrix, vehicle_matrix)
        x, y, z = rel_pos

        # x_div = 2**2 if x > 0 else 1 # TODO param
        # # Max front range (x>0) is 100m, other sides 50m
        # return x**2/x_div + y**2 < 50**2 and abs(z) < 30 # TODO param

        # Double radius in front
        return abs(z) < self.config.bb_save_radius and \
            abs(y) < self.config.bb_save_radius and \
            x < 2*self.config.bb_save_radius and \
            x > -self.config.bb_save_radius


    def get_points_in_bbox(self, vehicle_pos, vehicle_yaw, extent, lidar):
        """
            Checks for a given vehicle in ego coordinate system, how many LiDAR hit there are in its bounding box.
            :param vehicle_pos: Relative position of the vehicle w.r.t. the ego
            :param vehicle_yaw: Relative orientation of the vehicle w.r.t. the ego
            :param extent: List, Extent of the bounding box
            :param lidar: LiDAR point cloud
            :return: Returns the number of LiDAR hits within the bounding box of the
            vehicle
            """

        rotation_matrix = np.array([[np.cos(vehicle_yaw), -np.sin(vehicle_yaw), 0.0],
                                    [np.sin(vehicle_yaw), np.cos(vehicle_yaw), 0.0], [0.0, 0.0, 1.0]])

        # LiDAR in the with the vehicle as origin
        vehicle_lidar = (rotation_matrix.T @ (lidar - vehicle_pos).T).T

        # check points in bbox
        x, y, z = extent[0], extent[1], extent[2]
        num_points = ((vehicle_lidar[:, 0] < x) & (vehicle_lidar[:, 0] > -x) & (vehicle_lidar[:, 1] < y) &
                    (vehicle_lidar[:, 1] > -y) & (vehicle_lidar[:, 2] < z) & (vehicle_lidar[:, 2] > -z)).sum()
        return num_points


    def _get_forward_speed(self, transform=None, velocity=None):
        """
            Calculate the forward speed of the vehicle based on its transform and velocity.

            Args:
                transform (carla.Transform, optional): The transform of the vehicle. If not provided, it will be obtained from the vehicle.
                velocity (carla.Vector3D, optional): The velocity of the vehicle. If not provided, it will be obtained from the vehicle.

            Returns:
                float: The forward speed of the vehicle in m/s.
            """
        if not velocity:
            velocity = self._vehicle.get_velocity()

        if not transform:
            transform = self._vehicle.get_transform()

        # Convert the velocity vector to a NumPy array
        velocity_np = np.array([velocity.x, velocity.y, velocity.z])

        # Convert rotation angles from degrees to radians
        pitch_rad = np.deg2rad(transform.rotation.pitch)
        yaw_rad = np.deg2rad(transform.rotation.yaw)

        # Calculate the orientation vector based on pitch and yaw angles
        orientation_vector = np.array(
            [np.cos(pitch_rad) * np.cos(yaw_rad),
            np.cos(pitch_rad) * np.sin(yaw_rad),
            np.sin(pitch_rad)])

        # Calculate the forward speed by taking the dot product of velocity and orientation vectors
        forward_speed = np.dot(velocity_np, orientation_vector)

        return forward_speed
