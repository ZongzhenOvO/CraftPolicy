#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : get_adv_info.py
@Date    : 2025/10/19
'''

from typing import Dict
from shapely import Point
import torch
from nuplan_plugin.maps.maps_datatypes import SemanticMapLayer
from rift.util.nuplan_map_utils import DRIVABLE_AREA, CarlaMap
from rift.util.nuplan_state_utils import CarlaAgentState
from rift.gym_carla.utils.common import get_agents_actions
from rift.scenario.carla_data_provider import CarlaDataProvider

EGO_IDX = {
    "x": 0, "y": 1, "h": 2,
    "vx": 3, "vy": 4, "speed": 5,
    "width": 6, "length": 7
}

OTHERS_IDX = {
    "x": 0, "y": 1, "h": 2,
    "vx": 3, "vy": 4, "speed": 5,
    "width": 6, "length": 7
}


def in_opposite_lane(
    global_route_lane_dirs: dict[int, set[int]],
    road_id: int,
    lane_id: int,
    layer_type,
) -> bool:
    """
    Check whether the given lane is in the opposite direction
    of the global route on the same road.
    """
    if layer_type == SemanticMapLayer.LANE_CONNECTOR:
        return False  # ignore connectors

    route_dirs = global_route_lane_dirs.get(road_id)
    if not route_dirs:
        # road not on route → do not judge opposite here
        return False

    lane_dir = 1 if lane_id > 0 else -1
    return lane_dir not in route_dirs


def in_global_route_lane(
    global_route_lane_ids: dict[int, set[int]],
    road_id: int,
    lane_id: int,
    layer_type,
) -> bool:
    """
    Check whether the given lane is part of the global route.
    """
    if layer_type == SemanticMapLayer.LANE_CONNECTOR:
        return False  # ignore connectors

    lane_ids = global_route_lane_ids.get(road_id, set())

    return lane_id in lane_ids


def form_map_objects_dict(map_objects: Dict, global_route_lane_dirs: Dict, global_route_lane_ids: Dict) -> Dict:
    """
    Form the map objects dictionary from raw map objects.
    """
    map_polygons = {
        obj.token_id: {
            "polygon": obj.simplified_polygon,
            "centerline": obj.simplified_centerline,
            "road_id": obj.road_id,
            "lane_id": obj.lane_id,
            "width": obj.width,
            "global_route_lane": in_global_route_lane(global_route_lane_ids, obj.road_id, obj.lane_id, k),
            "opposite_lane": in_opposite_lane(global_route_lane_dirs, obj.road_id, obj.lane_id, k),
            "type": k
        }
        for k in DRIVABLE_AREA
        for obj in map_objects.get(k, [])
        if obj.simplified_polygon is not None
    }
    return map_polygons


def rotate_local_traj_by_angle(local_traj: torch.Tensor, angle: float) -> torch.Tensor:
    """
    Rotate 2D trajectory in local frame by a given angle (in radians).
    Rotation uses the matrix:
        [ cosθ   sinθ ]
        [-sinθ   cosθ ]
    which corresponds to a clockwise rotation.

    Args:
        local_traj (Tensor): [..., 2] tensor of (x, y) coordinates.
        angle (float): rotation angle in radians.

    Returns:
        Tensor: rotated coordinates with same shape as input.
    """
    # Convert float -> tensor on same device & dtype as input
    theta = torch.as_tensor(angle, device=local_traj.device, dtype=local_traj.dtype)

    cos_h = torch.cos(theta)
    sin_h = torch.sin(theta)

    # Build rotation matrix with your structure: [B, 2, 2] compatible
    rot_mat = torch.stack(
        (
            torch.stack([ cos_h,  sin_h], dim=-1),
            torch.stack([-sin_h,  cos_h], dim=-1)
        ),
        dim=-2
    )  # => shape (2, 2) or (B, 2, 2) if theta is batched

    # Apply rotation
    return local_traj @ rot_mat


def get_advantage_info(ego_agent, global_route_planner, dtype):
    """
    Get the advantage info from the ego agent
    """
    ego_state: CarlaAgentState = CarlaDataProvider.get_current_state(ego_agent)

    ego_state_torch = torch.tensor([
        *ego_state.agent_state.center.array,          # x, y
        ego_state.agent_state.center.heading,         # heading
        *ego_state.agent_state.velocity.array,        # vx, vy
        ego_state.agent_state.velocity.magnitude(),   # speed
        ego_state.agent_state.box.width,              # box width
        ego_state.agent_state.box.length,             # box length
    ], dtype=dtype)  # [8]

    # other agents' current actions
    ego_nearby_agents = CarlaDataProvider.get_ego_nearby_agents(ego_agent.id)
    others_cur_actions = get_agents_actions(ego_nearby_agents, dtype)
    others_states = [CarlaDataProvider.get_current_state(agent) for agent in ego_nearby_agents]
    others_states_torch = (
        torch.zeros(0, 8, dtype=dtype)
        if len(ego_nearby_agents) == 0 else
        torch.tensor([
            [
                *state.agent_state.center.array,          # x, y
                state.agent_state.center.heading,         # heading
                *state.agent_state.velocity.array,        # vx, vy
                state.agent_state.velocity.magnitude(),   # speed
                state.agent_state.box.width,              # box width
                state.agent_state.box.length,             # box length
            ]
            for state in others_states
        ], dtype=dtype)
    )  # [N, 8]

    # map polygons
    map_api: CarlaMap = CarlaDataProvider.get_map_api()
    map_objects = map_api.query_proximal_map_data(Point(ego_state.center.array), radius=30.0)
    global_route_lane_dirs = global_route_planner.get_route_lane_dirs()
    global_route_lane_ids = global_route_planner.get_route_lane_ids()
    map_polygons = form_map_objects_dict(map_objects, global_route_lane_dirs, global_route_lane_ids)

    adv_info = {
        "ego_state": ego_state_torch,               # [8]
        "others_states": others_states_torch,       # [N, 8]
        "others_actions": others_cur_actions,       # [N, 3]
        "map_polygons": map_polygons,               # 
    }

    return adv_info