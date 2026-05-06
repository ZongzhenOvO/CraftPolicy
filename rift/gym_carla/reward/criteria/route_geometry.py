import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, MultiPolygon
from typing import Iterable, Optional
from shapely.ops import unary_union

from rift.util.nuplan_map_utils import CarlaMap
from rift.util.nuplan_state_utils import CarlaAgentState


def _first_or_none(objs: Iterable):
    """Return the first element if present (results already distance-sorted)."""
    return next(iter(objs), None)


def _compute_dev_ratio(
    lat_dist: float,
    lane_width: float,
    safe_threshold: float = 0.0,
    softener: float = 1.0,
) -> float:
    """Common dev-ratio computation using a given lateral distance."""
    violation_length = max(lane_width * 0.5 - safe_threshold, 1e-6)

    violation_percent = (abs(lat_dist) - safe_threshold) / violation_length
    return max(0.0, min(1.0, violation_percent * softener))


def get_center_dev_ratio(
    point: Optional[Point] = None,
    centerline: Optional[LineString] = None,
    lane_width: float = 4.0,
    safe_threshold: float = 0.0,
    softener: float = 1.0,
    *,
    lateral_dist: Optional[float] = None,
) -> float:
    """
    Percentage (0-1) of lateral offset beyond safe threshold.

    Use `lateral_dist` when provided; otherwise compute from point/centerline.
    """
    if lateral_dist is None:
        if centerline is None or centerline.is_empty or point is None:
            return 1.0
        lateral_dist = point.distance(centerline)

    return _compute_dev_ratio(lateral_dist, lane_width, safe_threshold, softener)


def _speed_scaled_mask(mask: float, ego_vel: float, *, v_ref: float = 5.0, alpha: float = 2.0, apply: bool = True) -> float:
    """Apply bounded speed-based amplification to a binary mask when apply is True."""
    if not apply:
        return mask
    norm_speed = max(0.0, min(ego_vel / max(v_ref, 1e-6), 1.0))
    gain = 1.0 + alpha * norm_speed
    return mask * gain


def in_opposite_lane(
    global_route_lane_dirs: dict[int, set[int]],
    road_id: int,
    lane_id: int
) -> bool:
    """
    Check whether the given lane is in the opposite direction
    of the global route on the same road.
    """
    route_dirs = global_route_lane_dirs.get(road_id)
    if not route_dirs:
        # road not on route → do not judge opposite here
        return False

    lane_dir = 1 if lane_id > 0 else -1
    return lane_dir not in route_dirs


def in_emergency_lane(
    global_route_lane_ids: dict[int, set[int]],
    road_id: int,
    lane_id: int,
    ego_status: dict,
) -> bool:
    """
    Check whether the given lane is an emergency lane
    of the global route on the same road.
    """
    lane_ids = global_route_lane_ids.get(road_id, set())
    in_global_route = lane_id in lane_ids
    emergency = ego_status['emergency']
    return emergency and in_global_route


def get_division_points(car_footprint) -> np.ndarray:
    """Compute three longitudinal division points from the ego footprint."""
    vertices = np.stack([corner.array for corner in car_footprint.all_corners()], axis=0)  # [4, 2]

    front_center = 0.5 * (vertices[0] + vertices[3])  # FL + FR
    rear_center = 0.5 * (vertices[1] + vertices[2])   # RL + RR
    vec = front_center - rear_center

    fractions = np.array([[0.25], [0.5], [0.75]], dtype=vertices.dtype)  # [3, 1]
    return rear_center + fractions * vec  # [3, 2]


def within_map_objects(division_points, objs, majority_k = 2) -> bool:
    """Check if the ego is within the map object polygon using division points."""    
    drivable_polys = []
    for obj in objs:
        poly = obj.simplified_polygon
        if isinstance(poly, Polygon):
            drivable_polys.append(poly)
        elif isinstance(poly, MultiPolygon):
            drivable_polys.extend(list(poly.geoms))
    
    if not drivable_polys:
        # No drivable polygons found, return None
        return False

    drivable_poly = unary_union(drivable_polys)  # type: Polygon
    inside = shapely.contains_xy(drivable_poly, division_points[:, 0], division_points[:, 1])
    within_lane = bool(inside.sum() >= majority_k)
    return within_lane


def get_map_criteria(
    ego_state: CarlaAgentState,
    map_api: CarlaMap,
    radius: float = 15.0,
    majority_k: int = 2,
) -> tuple[int, int]:
    """
    Get map-based criteria: on-road and on-lane-connector flags.
    """
    ego_center = Point(ego_state.center.array)
    ego_division_points = get_division_points(ego_state.car_footprint)

    lane_objs = map_api.query_proximal_lane_data(ego_center, radius=radius)
    lane_connector_objs = map_api.query_proximal_lane_connector_data(ego_center, radius=radius)

    on_road = within_map_objects(ego_division_points, lane_objs + lane_connector_objs, majority_k=majority_k)
    on_lane_connector = within_map_objects(ego_division_points, lane_connector_objs, majority_k=majority_k)

    return on_road, on_lane_connector


def get_route_geometry(
    ego_state: CarlaAgentState,
    global_route_lane_dirs: dict[int, set[int]],
    global_route_lane_ids: dict[int, set[int]], 
    ego_status: dict, 
    progress_info: float,
    ego_vel: float,
    map_api: CarlaMap,
    ):
    """
    Args:
        ego_state: ego pose/state in CARLA frame.
        global_route_lane_dirs: dict mapping road_id to set of lane directions (1 for right, -1 for left).
        global_route_lane_ids: dict mapping road_id to set of lane ids.
        ego_status: dict containing ego vehicle status flags.
        map_api: map query helper.

    Returns:
        center_dev_ratio: float in [0, 1], percentage of lateral offset beyond safe band
        off_road: bool, whether the ego is outside lanes and connectors
        opposite_lane: bool, whether the ego is on the opposite lane (non-junction)
        emergency_lane: bool, whether the ego is on the emergency lane (non-junction)
    """
    ego_center = Point(ego_state.center.array)
    ego_division_points = get_division_points(ego_state.car_footprint)  # [3, 2]
    delta_progress, lateral_dist, heading_diff = progress_info

    lane_objs = map_api.query_proximal_lane_data(ego_center, radius=15.0)
    lane_connector_objs = map_api.query_proximal_lane_connector_data(ego_center, radius=15.0)
    nearest_lane = _first_or_none(lane_objs)

    if within_map_objects(ego_division_points, lane_objs + lane_connector_objs):
        # within the road
        off_road = 0.0
        if within_map_objects(ego_division_points, lane_connector_objs):
            # in the junction connector
            on_lane_connector = 1.0
            opposite_lane = 0.0
            emergency_lane = 0.0
            center_dev_ratio = get_center_dev_ratio(lateral_dist=lateral_dist)
        else:
            # no in the junction connector
            on_lane_connector = 0.0
            opposite_lane = in_opposite_lane(global_route_lane_dirs, nearest_lane.road_id, nearest_lane.lane_id)
            emergency_lane = in_emergency_lane(global_route_lane_ids, nearest_lane.road_id, nearest_lane.lane_id, ego_status)
            center_dev_ratio = get_center_dev_ratio(ego_center, nearest_lane.simplified_centerline, nearest_lane.width)
    else:
        off_road = 1.0
        on_lane_connector = 0.0
        opposite_lane = 0.0
        emergency_lane = 0.0
        center_dev_ratio = 1.0  # max deviation

    # Speed-aware amplification: only when caller indicates persistent violation.
    off_road = _speed_scaled_mask(off_road, ego_vel, apply=bool(off_road))
    emergency_lane = _speed_scaled_mask(emergency_lane, ego_vel, apply=bool(emergency_lane))

    return center_dev_ratio, off_road, opposite_lane, emergency_lane, on_lane_connector