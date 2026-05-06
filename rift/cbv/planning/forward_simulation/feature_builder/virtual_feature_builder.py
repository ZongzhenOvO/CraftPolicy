#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : virtual_feature_builder.py
@Date    : 2025/05/27
'''
import heapq
import torch
import numpy as np

from typing import Dict, List
from operator import itemgetter
from collections import defaultdict

from nuplan_plugin.maps.maps_datatypes import (
    SemanticMapLayer,
    TrafficLightStatusType,
)
from rift.cbv.planning.forward_simulation.feature_builder.history_feature_builder import CIDX, OIDX
from rift.cbv.planning.pluto.feature_builder.common import rotate_torch
from rift.gym_carla.utils.common import normalize_angle_torch


class VirtualPlutoFeatureBuilder():
    def __init__(self, max_agent=8, max_map_objs=60, map_radius=80, ref_radius=120, history_horizon=2.0, frame_rate=10) -> None:
        self.max_agent = max_agent
        self.max_map_objs = max_map_objs
        self.map_radius = map_radius
        self.ref_radius = ref_radius
        self.history_horizon = history_horizon
        self.frame_rate = frame_rate
        self.history_samples = int(self.history_horizon * self.frame_rate)

        self.sample_points = 20
        self.lane_speed_limit_mps = 14

        self.polygon_types = [
            SemanticMapLayer.LANE,
            SemanticMapLayer.LANE_CONNECTOR,
            SemanticMapLayer.CROSSWALK,
        ]

        self.LANE, self.CONN, self.CROSS = (
            SemanticMapLayer.LANE,
            SemanticMapLayer.LANE_CONNECTOR,
            SemanticMapLayer.CROSSWALK,
        )
    
    def build_feature(self,
        BG_center_features: torch.Tensor,          # [BG, Th, C1]
        BG_other_features: torch.Tensor,           # [BG, N, Th, C2]
        map_features: Dict[str, torch.Tensor],     # [BG] Dict of chunked map features
        ref_features: Dict[str, torch.Tensor],     # [BG] Dict of chunked ref features
    ) -> Dict:
        center = BG_center_features[:, -1, CIDX["rear_x"]: CIDX["rear_y"] + 1].clone()  # [BG, 2]
        angle = BG_center_features[:, -1, CIDX["rear_h"]].clone()                       # [BG]
        BG_virtual_features = {}

        BG_virtual_features["current_state"] = self.get_current_agent_state(BG_center_features)

        BG_virtual_features["agent"] = self.get_agent_features(BG_center_features, BG_other_features, center, angle)

        BG_virtual_features["static_objects"] = self.get_static_objects_features(BG_center_features, center, angle)

        BG_virtual_features["map"] = self.process_map_features(map_features, center, angle)

        BG_virtual_features["reference_line"] = self.process_reference_lines(ref_features, center, angle)
        return BG_virtual_features

    def get_current_agent_state(self,
        BG_center_feature: torch.Tensor,  # [BG, Th, C1]
    ) -> torch.Tensor:
        """
        Args:
            current_state: the current state of the agent
        """
        BG, _, _ = BG_center_feature.shape
        dtype = BG_center_feature.dtype
        device = BG_center_feature.device

        state = torch.cat([
            torch.zeros((BG, 3), dtype=dtype, device=device),             # [BG, 3]
            BG_center_feature[:, -1, CIDX["rear_vx"]:CIDX["rear_vx"]+1],  # [BG, 1]
            BG_center_feature[:, -1, CIDX["rear_ax"]:CIDX["rear_ax"]+1],  # [BG, 1]
            torch.zeros((BG, 1), dtype=dtype, device=device),             # [BG, 2]
            BG_center_feature[:, -1, CIDX["rear_angular_vel"]:CIDX["rear_angular_vel"]+1],  # [BG, 1]
        ],dim=-1)  # [BG, 7]

        return state

    def get_agent_features(self,
        BG_center_features: torch.Tensor,   # [BG, Th, C1]
        BG_other_features: torch.Tensor,    # [BG, N, Th, C2]
        center: torch.Tensor,               # [BG, 2] current rear axle position
        angle: torch.Tensor,                # [BG] current rear axle heading
    ):
        """
        Args:
            BG_center_features: the history features of the agents, shape [BG, Th, C1]
            BG_other_features: the history features of the other agents, shape [BG, N, Th, C2]
            center: the current rear axle position of the agents,   shape [BG, 2]
            angle: the current rear axle heading of the agents,     shape [BG]
        Returns:
            agent_features: a dictionary containing the features of the agents
        """
        BG_center_features = BG_center_features.unsqueeze(1)     # [BG, 1, Th, C1]

        agent_position = torch.cat(
            [BG_center_features[..., CIDX["rear_x"]:CIDX["rear_y"] + 1],
            BG_other_features[..., OIDX["center_x"]:OIDX["center_y"] + 1]], dim=1
            )  # [BG, N+1, Th, 2]
        # normalize the position to the center
        position = rotate_torch(agent_position, center, angle, True)  # [BG, N+1, Th, 2]

        agent_heading = torch.cat(
            [BG_center_features[..., CIDX["rear_h"]],
            BG_other_features[..., OIDX["center_h"]]], dim=1
            )  # [BG, N+1, Th]
        # normalize the heading to the center
        heading = normalize_angle_torch(agent_heading - angle[:, None, None])  # [BG, N+1, Th]
                
        agent_velocity = torch.cat(
            [BG_center_features[..., CIDX["rear_global_vx"]:CIDX["rear_global_vy"] + 1],
            BG_other_features[..., OIDX["center_vx"]:OIDX["center_vy"] + 1]], dim=1
            )  # [BG, N+1, Th, 2]
        # normalize the velocity to the center
        velocity = rotate_torch(agent_velocity, center, angle, False)  # [BG, N+1, Th, 2]

        shape = torch.cat(
            [BG_center_features[..., CIDX["width"]:CIDX["length"] + 1],
            BG_other_features[..., OIDX["width"]:OIDX["length"] + 1]], dim=1
            )  # [BG, N+1, Th, 2]
        
        category = torch.cat(
            [BG_center_features[..., -1, CIDX["category"]],
            BG_other_features[..., -1, OIDX["category"]]], dim=1
            ).to(torch.int8) # [BG, N+1]
        
        valid_mask = torch.cat(
            [BG_center_features[..., CIDX["valid_mask"]],
             BG_other_features[..., OIDX["valid_mask"]]], dim=1
            ).bool()  # [BG, N+1, Th]

        return {
            "position": position,       # [BG, N+1, Th, 2]
            "heading": heading,         # [BG, N+1, Th]
            "velocity": velocity,       # [BG, N+1, Th, 2]
            "shape": shape,             # [BG, N+1, Th, 2]
            "category": category,       # [BG, N+1]
            "valid_mask": valid_mask,   # [BG, N+1, Th]
        }

    def get_static_objects_features(self,
        BG_center_features: torch.Tensor,  # [BG, Th, C1]
        center: torch.Tensor,              # [BG, 2]
        angle: torch.Tensor,               # [BG]
    ) -> Dict[str, torch.Tensor]:
        # currently don't have any static objects
        BG, _, _ = BG_center_features.shape
        dtype, device = BG_center_features.dtype, BG_center_features.device
        static_objects = torch.zeros((BG, 0, 6), dtype=dtype, device=device)
        position = rotate_torch(static_objects[..., :2], center, angle, True)  # [BG, Ns, 2]
        heading = static_objects[..., 2] - angle[:, None]  # [BG, Ns]
        valid_mask = torch.zeros((BG, 0), dtype=torch.bool, device=device)
        return {
            "position": position,                     # [BG, Ns, 2]
            "heading": heading,                       # [BG, Ns]
            "shape": static_objects[..., 3:5],        # [BG, Ns, 2]
            "category": static_objects[..., -1],      # [BG, Ns]
            "valid_mask": valid_mask,                 # [BG, Ns]
        }

    def process_map_features(self,
        map_features: Dict[str, torch.Tensor],
        center: torch.Tensor,                # [BG, 2]
        angle: torch.Tensor,                 # [BG]
    ) -> Dict[str, torch.Tensor]:
        """
        Process the map features to normalize them to the current agent's position and heading.
        Args:
            map_features: a dictionary containing the map features
            center: the current rear axle position of the agents,   shape [BG, 2]
            angle: the current rear axle heading of the agents,     shape [BG]
        Returns:
            processed_map_features: a dictionary containing the processed map features
        """
        norm_map_features = {
            k: v.clone()
            for k, v in map_features.items()
        }
        # normalize the map features to the current agent's position and heading
        norm_map_features["point_position"] = rotate_torch(
            norm_map_features["point_position"], center, angle, True
        )  # [BG, M, 3, P, 2]
        norm_map_features["point_vector"] = rotate_torch(
            norm_map_features["point_vector"], center, angle, False
        )  # [BG, M, 3, P, 2]
        norm_map_features["point_orientation"] = normalize_angle_torch(norm_map_features["point_orientation"] - angle[:, None, None, None])  # [BG, M, 3, P]

        polygon_center_pos = rotate_torch(
            norm_map_features["polygon_center"][..., :2], center, angle, True
        )  # [BG, M, 2]
        polygon_center_heading = norm_map_features["polygon_center"][..., 2] - angle[:, None]  # [BG, M]
        norm_map_features["polygon_center"] = torch.cat(
            [polygon_center_pos, polygon_center_heading.unsqueeze(-1)], dim=-1
        )  # [BG, M, 3]
        norm_map_features["polygon_position"] = rotate_torch(
            norm_map_features["polygon_position"], center, angle, True
        )  # [BG, M, 2]
        norm_map_features["polygon_orientation"] = normalize_angle_torch(norm_map_features["polygon_orientation"] - angle[:, None])  # [BG, M]

        return norm_map_features

    def process_reference_lines(self,
        ref_features: Dict[str, torch.Tensor],
        center: torch.Tensor,                # [BG, 2]
        angle: torch.Tensor,                 # [BG]
    ) -> Dict[str, torch.Tensor]:
        """
        Process the reference line features to normalize them to the current agent's position and heading.
        Args:
            ref_line_features: a dictionary containing the reference line features
            center: the current rear axle position of the agents,   shape [BG, 2]
            angle: the current rear axle heading of the agents,     shape [BG]
        Returns:
            processed_ref_line_features: a dictionary containing the processed reference line features
        """
        ref_position = ref_features["position"]  # [BG, R, N, 2]
        ref_vector = ref_features["vector"]      # [BG, R, N, 2]
        ref_orientation = ref_features["orientation"]  # [BG, R, N]
        ref_valid_mask = ref_features["valid_mask"]  # [BG, R, N]
        # normalize
        position = rotate_torch(ref_position, center, angle, True)                   # [BG, R, N, 2]
        vector = rotate_torch(ref_vector, center, angle, False)                      # [BG, R, N, 2]
        orientation = normalize_angle_torch(ref_orientation - angle[:, None, None])  # [BG, R, N]

        return {
            "position": position,                        # [BG, R, N, 2]
            "vector": vector,                            # [BG, R, N, 2]
            "orientation": orientation,                  # [BG, R, N]
            "valid_mask": ref_valid_mask,                # [BG, R, N]
        }

    def get_map_features(self, map_objects, road_ids, cur_loc, device):
        """
        Args:
            map_objects: a dictionary containing the map objects, with keys as SemanticMapLayer and values as lists of map objects.
            road_ids: a set of road ids that are part of the global route.
            cur_loc: the current location of the agent, shape [2].
            device: the device to put the tensors on.
        Returns:
            map_features: a dictionary containing the processed map features.
        """
        # (distance, layer, obj)
        all_objs = [
            (obj.distance, self.LANE,  obj) for obj in map_objects[self.LANE]
        ] + [
            (obj.distance, self.CONN,  obj) for obj in map_objects[self.CONN]
        ] + [
            (obj.distance, self.CROSS, obj) for obj in map_objects[self.CROSS]
        ]

        # only keep the closest `max_map_objs` objects
        closest = heapq.nsmallest(self.max_map_objs, all_objs, key=itemgetter(0))

        # group the objects by their layer
        buckets = defaultdict(list)          # {layer: [obj, ...]}
        for _, layer, obj in closest:
            buckets[layer].append(obj)

        lane_objects = (buckets[self.LANE] + buckets[self.CONN])  # lane and connector
        crosswalk_objects = buckets[self.CROSS]  # crosswalk

        object_ids   = {obj.token_id: i for i, obj in enumerate(lane_objects + crosswalk_objects)}
        object_types = (
            [self.LANE]  * len(buckets[self.LANE])   +
            [self.CONN]  * len(buckets[self.CONN])   +
            [self.CROSS] * len(buckets[self.CROSS])
        )
        # M -> total number of map objects  P -> number of sample points per object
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
            polygon_tl_status[idx] = TrafficLightStatusType.GREEN        # assume all the traffic light is Green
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

        # filter out the polygons that are not in the radius
        valid_mask = np.abs(point_position[:, 0, :, :2] - cur_loc).max(-1) < self.map_radius  # [M, P]
        valid_polygon = valid_mask.any(-1)  # [M,]

        map_features = {
            "point_position": torch.from_numpy(point_position[valid_polygon]).to(device),
            "point_vector": torch.from_numpy(point_vector[valid_polygon]).to(device),
            "point_orientation": torch.from_numpy(point_orientation[valid_polygon]).to(device),
            "point_side": torch.from_numpy(point_side[valid_polygon]).to(device),
            "polygon_center": torch.from_numpy(polygon_center[valid_polygon]).to(device),
            "polygon_position": torch.from_numpy(polygon_position[valid_polygon]).to(device),
            "polygon_orientation": torch.from_numpy(polygon_orientation[valid_polygon]).to(device),
            "polygon_type": torch.from_numpy(polygon_type[valid_polygon]).to(device),
            "polygon_on_route": torch.from_numpy(polygon_on_route[valid_polygon]).to(device),
            "polygon_tl_status": torch.from_numpy(polygon_tl_status[valid_polygon]).to(device),
            "polygon_has_speed_limit": torch.from_numpy(polygon_has_speed_limit[valid_polygon]).to(device),
            "polygon_speed_limit": torch.from_numpy(polygon_speed_limit[valid_polygon]).to(device),
            "polygon_road_block_id": torch.from_numpy(polygon_road_block_id[valid_polygon]).to(device),
            "valid_mask": torch.from_numpy(valid_mask[valid_polygon]).to(device),
        }

        return map_features
    
    def get_reference_line_features(self,
        reference_lines: List[np.ndarray],    # [R][Tref, 3]
        device,
    ) -> Dict[str, torch.Tensor]:
        n_points = int(self.ref_radius)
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
        
        ref_features = {
            "position": torch.from_numpy(position).to(device),          # [R, Tref, 2]
            "vector": torch.from_numpy(vector).to(device),              # [R, Tref, 2]
            "orientation": torch.from_numpy(orientation).to(device),    # [R, Tref]
            "valid_mask": torch.from_numpy(valid_mask).to(device)       # [R, Tref]
        }

        return ref_features
        
