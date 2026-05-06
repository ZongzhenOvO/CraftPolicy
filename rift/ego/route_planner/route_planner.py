#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : route_planner.py
@Date    : 2023/10/4
"""

from collections import deque
import carla
import numpy as np
from agents.navigation.local_planner import RoadOption
from rift.gym_carla.utils.misc import distance_vehicle, is_within_distance_ahead, compute_magnitude_angle
from rift.scenario.carla_data_provider import CarlaDataProvider
from rift.util.nuplan_state_utils import CarlaAgentState


def _wrap_to_pi(angle: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class EgoRoutePlanner():
    def __init__(self, env_params):
        self._world = CarlaDataProvider.get_world()
        self._map = self._world.get_map()

        self._max_rest_route_length = 150
        self._sampling_radius = 1.0
        self._min_distance = 4
        self._last_traffic_light = None
        self._proximity_threshold = 15.0
        self._buffer_size = 12
        self.window_size = 4
        self.frame_rate = env_params['frame_rate']
        self.dt = 1.0 / self.frame_rate

        self.init_global_route = None
        self.route_positions = None
        self.route_cumulative_distances = None
        self.route_accum_perc = None
        self.route_forward_vectors = None
        self.local_route_waypoints = None
        self.rest_route_waypoints = None

    def reset(self, vehicle, init_waypoints):
        self._vehicle = vehicle

        self.local_route_waypoints = []
        self.rest_route_waypoints = []

        self._waypoint_buffer = deque(maxlen=self._buffer_size)  # the local buffer to store the pop waypoint in the waypoints queue

        start_waypoint = self._map.get_waypoint(self._vehicle.get_location())
        
        self.set_init_global_route(init_waypoints)  # set the initial global route

        self._waypoints_queue = deque(maxlen=len(init_waypoints) + 10)  # the global waypoints queue from the global route
        for i, waypoint in enumerate(init_waypoints):
            if i == 0:
                self._waypoints_queue.append((waypoint, compute_connection(start_waypoint, waypoint)))
            else:
                self._waypoints_queue.append((waypoint, compute_connection(init_waypoints[i - 1], waypoint)))

        self._compute_next_waypoints(k=5)  # add some extra waypoints for the preview lane distance calculation

    def set_init_global_route(self, init_waypoints):
        # extend waypoints to avoid boundary effects
        extended_waypoints = add_extra_waypoints(init_waypoints, extra_k=10, sampling_radius=self._sampling_radius)
        # left-hand coordinate system to right-hand coordinate system
        xs = np.array([tr.transform.location.x for tr in extended_waypoints], dtype=np.float32)
        ys = np.array([-tr.transform.location.y for tr in extended_waypoints], dtype=np.float32)
        yaws = np.array([-np.deg2rad(tr.transform.rotation.yaw) for tr in extended_waypoints], dtype=np.float32)
        self.init_global_route = np.stack([xs, ys, yaws], axis=-1)

        # for route progress calculation
        self.route_positions = np.stack([xs, ys], axis=-1)
        self._route_index = 0
        self._frenet_delta_s = 0.0
        self._frenet_lateral_d = 0.0
        self._heading_diff = 0.0

        # for lane direction checking
        self.route_lane_dirs = {}
        self.route_lane_ids = {}
        for wp in init_waypoints:
            if wp.lane_id == 0:
                continue
            # direction
            self.route_lane_dirs.setdefault(
                wp.road_id, set()
            ).add(1 if wp.lane_id > 0 else -1)
            # id
            self.route_lane_ids.setdefault(
                wp.road_id, set()
            ).add(wp.lane_id)

    def update_route_progress(self):
        state: CarlaAgentState = CarlaDataProvider.get_current_state(self._vehicle)
        p = state.center.array    # [x, y]
        v = state.agent_state.velocity.array  # [vx, vy]
        ego_yaw = state.center.heading  # radians

        start = max(0, self._route_index - 1)
        end = min(len(self.route_positions) - 1, self._route_index + self.window_size + 1)
        if end <= start:
            self._frenet_delta_s = 0.0
            self._frenet_lateral_d = 0.0
            return

        p0 = self.route_positions[start:end]
        p1 = self.route_positions[start+1:end+1]
        seg = p1 - p0                               # [M,2]
        seg_len_sq = np.sum(seg * seg, axis=1)      # [M]

        valid = seg_len_sq > 1e-6
        if not np.any(valid):
            self._frenet_delta_s = 0.0
            self._frenet_lateral_d = 0.0
            return

        seg_v = seg[valid]
        p0_v = p0[valid]
        seg_len_sq_v = seg_len_sq[valid]

        # projection t
        w = p - p0_v                                # [Mv,2]
        t = np.sum(w * seg_v, axis=1) / seg_len_sq_v
        t = np.clip(t, 0.0, 1.0)

        proj = p0_v + seg_v * t[:, None]
        diff = p - proj
        dist_sq = np.sum(diff * diff, axis=1)

        k = int(np.argmin(dist_sq))
        best_dist_sq = float(dist_sq[k])

        seg_best = seg_v[k]
        proj_best = proj[k]

        # ========= (1) heading diff =========
        route_yaw = float(np.arctan2(seg_best[1], seg_best[0]))  # radians
        self._heading_diff = _wrap_to_pi(ego_yaw - route_yaw)
        
        # ========= (2) longitudinal progress =========
        seg_len = float(np.linalg.norm(seg_best))
        t_hat = seg_best / max(seg_len, 1e-6)

        v_parallel = max(float(np.dot(v, t_hat)), 0.0)
        self._frenet_delta_s = v_parallel * self.dt

        # ========= (3) lateral offset =========
        pos_rel = p - proj_best
        cross = seg_best[0] * pos_rel[1] - seg_best[1] * pos_rel[0]
        self._frenet_lateral_d = float(np.sign(cross) * np.sqrt(best_dist_sq))
        
        # ========= (4) update route index =========
        valid_idx = np.nonzero(valid)[0][k]
        best_idx = start + int(valid_idx)
        self._route_index = max(self._route_index, best_idx)

    def get_route_progress(self):
        return self._frenet_delta_s, self._frenet_lateral_d, self._heading_diff

    def get_init_global_route(self):
        return self.init_global_route

    def get_advantage_global_route(self, backward_distance: float = 20.0, forward_distance: float = 100.0):
        backward_points = int(np.ceil(backward_distance / self._sampling_radius))
        forward_points = int(np.ceil(forward_distance / self._sampling_radius))
        start = max(self._route_index - backward_points, 0)
        end = min(len(self.init_global_route), max(self._route_index + forward_points + 2, start + 2))
        return self.init_global_route[start:end]

    def get_route_lane_dirs(self):
        return self.route_lane_dirs
    
    def get_route_lane_ids(self):
        return self.route_lane_ids

    def _compute_next_waypoints(self, k=1):
        """
            Add new waypoints to the trajectory queue.
            :param k: how many waypoints to compute
            :return:
        """
        # check we do not overflow the queue
        available_entries = self._waypoints_queue.maxlen - len(self._waypoints_queue)
        k = min(available_entries, k)

        for _ in range(k):
            last_waypoint = self._waypoints_queue[-1][0]
            next_waypoints = list(last_waypoint.next(self._sampling_radius))

            if len(next_waypoints) == 1:
                # only one option available ==> lanefollowing
                next_waypoint = next_waypoints[0]
                road_option = RoadOption.LANEFOLLOW
            else:
                # random choice between the possible options
                options = retrieve_options(next_waypoints, last_waypoint)
                if not options:
                    break
                
                rng = CarlaDataProvider.get_scenario_rng()
                chosen_index = int(rng.choice(len(options)))
                road_option = options[chosen_index]
                next_waypoint = next_waypoints[chosen_index]

            self._waypoints_queue.append((next_waypoint, road_option))

    def run_step(self):
        # the following target means the next one
        self.local_route_waypoints, self.rest_route_waypoints = self._get_waypoints()

        # update route progress
        self.update_route_progress()

        return self.local_route_waypoints, self.rest_route_waypoints

    def _get_waypoints(self):
        """
            Execute one step of local planning which involves running the longitudinal and lateral PID controllers to
            follow the waypoints trajectory.
            step 1: if the current local waypoint buffer is not full, then pop waypoints from the global queue to fill the local
            step 2: check whether the current local waypoint buffer got too closed waypoints, if so, remove the too closed local waypoints
        """

        # step 1: if the current local waypoint buffer is not full, then pop waypoints from the global queue to fill the local
        while len(self._waypoint_buffer) < self._buffer_size:
            if self._waypoints_queue:
                self._waypoint_buffer.append(self._waypoints_queue.popleft())
            else:
                break

        # step 2: check whether the current local waypoint buffer got too closed waypoints, if so, remove the too closed local waypoints
        vehicle_transform = self._vehicle.get_transform()
        max_index = -1
        farthest_in_range = -np.inf
        for i, (waypoint, _) in enumerate(self._waypoint_buffer):
            distance = distance_vehicle(waypoint, vehicle_transform)
            if self._min_distance > distance > farthest_in_range:
                farthest_in_range = distance
                max_index = i
        if max_index >= 0:
            for i in range(max_index - 1):
                if len(self._waypoint_buffer) >= 2:
                    self._waypoint_buffer.popleft()  # remove the already passed waypoints

        # step 3: retrieve the waypoints and the target point information from the local waypoint buffer
        local_route_waypoints = []
        rest_route_waypoints = []
        for i, (waypoint, _) in enumerate(self._waypoint_buffer):  # get the waypoint data from the waypoint buffer
            local_route_waypoints.append(waypoint)
            rest_route_waypoints.append(waypoint)

        for i, (waypoint, _) in enumerate(self._waypoints_queue):
            if i < self._max_rest_route_length:
                rest_route_waypoints.append(waypoint)
            else:
                break
        
        return local_route_waypoints, rest_route_waypoints

    def _get_hazard(self):
        # retrieve relevant elements for safe navigation, i.e.: traffic lights
        # and other vehicles
        actor_list = self._world.get_actors()
        vehicle_list = actor_list.filter("*vehicle*")
        lights_list = actor_list.filter("*traffic_light*")

        # check possible obstacles
        hazard_vehicle_ids = self._is_vehicle_hazard(vehicle_list)

        # check for the state of the traffic lights
        light_state = self._is_light_red_us_style(lights_list)

        return light_state, hazard_vehicle_ids

    def _is_vehicle_hazard(self, vehicle_list):
        """
            Check if a given vehicle is an obstacle in our way. To this end we take
            into account the road and lane the target vehicle is on and run a
            geometry test to check if the target vehicle is under a certain distance
            in front of our ego vehicle.
            WARNING: This method is an approximation that could fail for very large vehicles, which center is actually on a different lane but their extension falls within the ego vehicle lane.
            :param vehicle_list: list of potential obstacle to check
            :return: a tuple given by (bool_flag, vehicle), where
                - bool_flag is True if there is a vehicle ahead blocking us and False otherwise
                - vehicle is the blocker object itself
        """

        ego_vehicle_location = self._vehicle.get_location()
        ego_vehicle_waypoint = self._map.get_waypoint(ego_vehicle_location)
        hazard_vehicle_ids = []

        for target_vehicle in vehicle_list:
            # do not account for the ego vehicle
            if target_vehicle.id == self._vehicle.id:
                continue

            # if the object is not in our lane it's not an obstacle
            target_vehicle_waypoint = self._map.get_waypoint(target_vehicle.get_location())
            if target_vehicle_waypoint.road_id != ego_vehicle_waypoint.road_id or target_vehicle_waypoint.lane_id != ego_vehicle_waypoint.lane_id:
                continue

            target_trans = target_vehicle.get_transform()
            if is_within_distance_ahead(target_trans, self._vehicle.get_transform(), self._proximity_threshold):
                hazard_vehicle_ids.append(target_vehicle.id)

        return hazard_vehicle_ids

    def _is_light_red_us_style(self, lights_list):
        """
            This method is specialized to check US style traffic lights.
            :param lights_list: list containing TrafficLight objects
            :return: a tuple given by (bool_flag, traffic_light), where
                - bool_flag is True if there is a traffic light in RED affecting us and False otherwise
                - traffic_light is the object itself or None if there is no red traffic light affecting us
        """
        ego_vehicle_location = self._vehicle.get_location()
        ego_vehicle_waypoint = self._map.get_waypoint(ego_vehicle_location)

        if ego_vehicle_waypoint.is_intersection:
            # It is too late. Do not block the intersection! Keep going!
            return False

        if ego_vehicle_waypoint.is_intersection:
            potential_lights = []
            min_angle = 180.0
            sel_magnitude = 0.0
            sel_traffic_light = None
            for traffic_light in lights_list:
                loc = traffic_light.get_location()
                magnitude, angle = compute_magnitude_angle(loc, ego_vehicle_location, self._vehicle.get_transform().rotation.yaw)
                if magnitude < 80.0 and angle < min(25.0, min_angle):
                    sel_magnitude = magnitude
                    sel_traffic_light = traffic_light
                    min_angle = angle

            if sel_traffic_light is not None:
                if self._last_traffic_light is None:
                    self._last_traffic_light = sel_traffic_light

                if self._last_traffic_light.state == carla.libcarla.TrafficLightState.Red:
                    return True
            else:
                self._last_traffic_light = None

        return False
    
    def vis_route(self):
        from rift.gym_carla.visualization.visualize import draw_route
        # only draw the target waypoints
        # draw_waypoints(self.world, self.local_route_waypoints, frame_rate=self.frame_rate)
        # draw the global route in bbox form
        draw_route(self._world, self._vehicle, self.local_route_waypoints, frame_rate=self.frame_rate)


def retrieve_options(list_waypoints, current_waypoint):
    """
        Compute the type of connection between the current active waypoint and the multiple waypoints present in
        list_waypoints. The result is encoded as a list of RoadOption enums.
        :param list_waypoints: list with the possible target waypoints in case of multiple options
        :param current_waypoint: current active waypoint
        :return: list of RoadOption enums representing the type of connection from the active waypoint to each candidate in list_waypoints
    """
    options = []
    for next_waypoint in list_waypoints:
        # this is needed because something we are linking to
        # the beggining of an intersection, therefore the
        # variation in angle is small
        next_next_waypoint = next_waypoint.next(3.0)[0]
        link = compute_connection(current_waypoint, next_next_waypoint)
        options.append(link)

    return options


def compute_connection(current_waypoint, next_waypoint):
    """
        Compute the type of topological connection between an active waypoint (current_waypoint) and a target waypoint
        (next_waypoint).
        :param current_waypoint: active waypoint
        :param next_waypoint: target waypoint
        :return: the type of topological connection encoded as a RoadOption enum:
            RoadOption.STRAIGHT
            RoadOption.LEFT
            RoadOption.RIGHT
    """
    n = next_waypoint.transform.rotation.yaw
    n = n % 360.0

    c = current_waypoint.transform.rotation.yaw
    c = c % 360.0

    diff_angle = (n - c) % 180.0
    if diff_angle < 1.0:
        return RoadOption.STRAIGHT
    elif diff_angle > 90.0:
        return RoadOption.LEFT
    else:
        return RoadOption.RIGHT


def add_extra_waypoints(init_waypoints, extra_k=10, sampling_radius=1.0):
    """
        Add extra waypoints at the end of the initial waypoints list to facilitate route following.
        :param init_waypoints: list of initial waypoints
        :param extra_k: number of extra waypoints to add
        :param sampling_radius: distance between two consecutive waypoints
        :return: the extended list of waypoints
    """
    last_waypoint = init_waypoints[-1]
    for _ in range(extra_k):
        next_waypoints = list(last_waypoint.next(sampling_radius))
        if len(next_waypoints) == 0:
            break
        last_waypoint = next_waypoints[0]
        init_waypoints.append(last_waypoint)
    return init_waypoints


def smooth_interpolate_route(
    route_xy,
    base_spacing=1.0,
    sharp_turn_deg=35.0,
    max_refine_factor=3.0,
):
    """
    Smooth only hard corners using a local weighted filter.
    This function does NOT globally smooth the full route; only severe bends
    (e.g. ~45 deg / ~90 deg folds) and their nearby points are adjusted.
    """
    route_xy = np.asarray(route_xy, dtype=np.float32)
    route_xy = _remove_duplicate_points(route_xy)
    if route_xy.shape[0] < 3:
        return route_xy

    # Only treat very sharp bends as "hard corners".
    corner_threshold = max(25.0, float(sharp_turn_deg))
    turn_angles = _compute_turn_angles(route_xy)
    turn_deg = np.rad2deg(turn_angles)
    hard_corner_exists = bool(np.any(turn_deg[1:-1] >= corner_threshold))
    if not hard_corner_exists:
        return route_xy

    # Densify only when hard corners exist, to provide enough DOF for local smoothing.
    work_route = _resample_polyline(route_xy, spacing=max(base_spacing, 1e-3))
    if work_route.shape[0] < 3:
        return work_route

    work_turn_angles = _compute_turn_angles(work_route)
    work_turn_deg = np.rad2deg(work_turn_angles)
    denom = max(90.0 - corner_threshold, 1e-3)
    corner_strength = np.zeros((work_route.shape[0],), dtype=np.float32)
    corner_strength[1:-1] = np.clip((work_turn_deg[1:-1] - corner_threshold) / denom, 0.0, 1.0)
    if float(np.max(corner_strength)) < 1e-6:
        return work_route

    # Expand to local neighborhood so transitions are smooth.
    corner_strength = _expand_local_strength(corner_strength, steps=2, decay=0.65)
    corner_strength[0] = 0.0
    corner_strength[-1] = 0.0

    severity = float(np.max(corner_strength))
    passes = 3 + int(np.ceil(max_refine_factor * severity))
    alpha_base = 0.46

    smoothed = _weighted_local_laplacian(
        work_route,
        weights=corner_strength,
        passes=passes,
        alpha_base=alpha_base,
    )

    # Cap displacement to keep topology stable for downstream route projection.
    per_point_cap = (2.0 * max(base_spacing, 1e-3)) * corner_strength
    disp = smoothed - work_route
    disp_norm = np.linalg.norm(disp, axis=1)
    scale = np.ones_like(disp_norm, dtype=np.float32)
    valid = disp_norm > 1e-6
    scale[valid] = np.minimum(1.0, per_point_cap[valid] / disp_norm[valid])
    smoothed = work_route + disp * scale[:, None]

    return smoothed.astype(np.float32)


def _compute_turn_angles(route_xy):
    """Return interior turning angle at each waypoint index (radians)."""
    n = route_xy.shape[0]
    turn_angles = np.zeros(n, dtype=np.float32)
    for i in range(1, n - 1):
        v0 = route_xy[i] - route_xy[i - 1]
        v1 = route_xy[i + 1] - route_xy[i]
        l0 = float(np.linalg.norm(v0))
        l1 = float(np.linalg.norm(v1))
        if l0 < 1e-6 or l1 < 1e-6:
            continue
        cos_a = float(np.dot(v0, v1) / (l0 * l1))
        cos_a = float(np.clip(cos_a, -1.0, 1.0))
        turn_angles[i] = np.arccos(cos_a)
    return turn_angles


def _remove_duplicate_points(route_xy):
    """Remove consecutive duplicate points."""
    route_xy = np.asarray(route_xy, dtype=np.float32)
    if route_xy.shape[0] <= 1:
        return route_xy
    filtered = [route_xy[0]]
    for p in route_xy[1:]:
        if np.linalg.norm(p - filtered[-1]) > 1e-3:
            filtered.append(p)
    return np.asarray(filtered, dtype=np.float32)


def _resample_polyline(route_xy, spacing=1.0):
    """Arc-length resampling with approximately uniform spacing."""
    route_xy = np.asarray(route_xy, dtype=np.float32)
    if route_xy.shape[0] < 2:
        return route_xy

    seg = route_xy[1:] - route_xy[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.zeros((route_xy.shape[0],), dtype=np.float32)
    cum[1:] = np.cumsum(seg_len, dtype=np.float32)
    total_len = float(cum[-1])
    if total_len < 1e-6:
        return route_xy[:1]

    spacing = max(float(spacing), 1e-3)
    n = max(2, int(np.ceil(total_len / spacing)) + 1)
    targets = np.linspace(0.0, total_len, n, dtype=np.float32)

    out = np.zeros((n, 2), dtype=np.float32)
    seg_idx = 0
    for i, s in enumerate(targets):
        while seg_idx < len(seg_len) - 1 and s > cum[seg_idx + 1]:
            seg_idx += 1
        s0 = float(cum[seg_idx])
        s1 = float(cum[seg_idx + 1])
        if s1 - s0 < 1e-6:
            out[i] = route_xy[seg_idx]
            continue
        t = (s - s0) / (s1 - s0)
        out[i] = route_xy[seg_idx] * (1.0 - t) + route_xy[seg_idx + 1] * t
    return out


def _expand_local_strength(weights, steps=2, decay=0.65):
    """Diffuse corner weights to nearby indices for smoother local transitions."""
    w = np.asarray(weights, dtype=np.float32).copy()
    if w.size == 0 or steps <= 0:
        return w
    for _ in range(int(steps)):
        left = np.zeros_like(w)
        right = np.zeros_like(w)
        left[1:] = w[:-1]
        right[:-1] = w[1:]
        w = np.maximum.reduce([w, decay * left, decay * right])
    return np.clip(w, 0.0, 1.0)


def _weighted_local_laplacian(route_xy, weights, passes=4, alpha_base=0.46):
    """
    Iterative Laplacian smoothing with per-point weights.
    Points with zero weight are kept unchanged.
    """
    route_xy = np.asarray(route_xy, dtype=np.float32)
    weights = np.asarray(weights, dtype=np.float32)
    n = route_xy.shape[0]
    if n < 3 or passes <= 0:
        return route_xy

    alpha = np.clip(alpha_base * weights, 0.0, 0.5).astype(np.float32)
    out = route_xy.copy()
    base = route_xy.copy()

    for _ in range(int(passes)):
        prev = out.copy()
        lap = 0.5 * (prev[:-2] + prev[2:]) - prev[1:-1]
        out[1:-1] = prev[1:-1] + alpha[1:-1, None] * lap
        # lock endpoints to avoid drifting at route boundaries
        out[0] = base[0]
        out[1] = base[1]
        out[-2] = base[-2]
        out[-1] = base[-1]
    return out.astype(np.float32)


def compute_route_yaws(route_xy):
    """Compute heading from route tangents in right-hand coordinates."""
    route_xy = np.asarray(route_xy, dtype=np.float32)
    n = route_xy.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    if n == 1:
        return np.zeros((1,), dtype=np.float32)

    dxy = np.zeros_like(route_xy, dtype=np.float32)
    dxy[0] = route_xy[1] - route_xy[0]
    dxy[-1] = route_xy[-1] - route_xy[-2]
    if n > 2:
        dxy[1:-1] = route_xy[2:] - route_xy[:-2]
    return np.arctan2(dxy[:, 1], dxy[:, 0]).astype(np.float32)
