import torch

from rift.ego.forward_simulation.traj_eval.collision_check import get_collision_matrix
from rift.ego.forward_simulation.traj_eval.route_geometry_check import get_route_geometry_matrix
from rift.ego.forward_simulation.traj_eval.route_progress_check import get_delta_progress_matrix, get_progress_matrix
from rift.gym_carla.reward.reward_model import REWARD_MODELS


def stop_violation_check(
    delta_progress,
    need_stop_mask: torch.Tensor | None = None,
    dist_thresh_stop: float = 5.0,
    dist_thresh_go: float = 5.0,
):
    """
    Evaluates stop/go compliance with zone-aware thresholds and provides a
    fallback for relative optimization.
    
    Args:
        delta_progress (torch.Tensor): Per-step progress tensor of shape [B, G, T].
        need_stop_mask (torch.Tensor | None): Boolean tensor of shape [B, 1] (broadcastable to [B, G])
            indicating whether each batch element should stop (True) or go (False). If None, all are treated as stop.
        dist_thresh_stop (float): Distance threshold to define a 'stop' when a stop is required.
        dist_thresh_go (float): Distance threshold to define 'go' (i.e., require movement) when a stop is not required.

    Returns:
        torch.Tensor: Boolean violation matrix of shape [B, G]. 
                      True indicates a violation (failed to satisfy stop/go).
    """
    device = delta_progress.device

    if need_stop_mask is None:
        need_stop_mask = torch.ones((delta_progress.shape[0], 1), device=device, dtype=torch.bool)

    # Choose threshold per batch element depending on whether a stop or go is expected
    dist_thresh = torch.where(
        need_stop_mask,
        torch.as_tensor(dist_thresh_stop, device=device, dtype=delta_progress.dtype),
        torch.as_tensor(dist_thresh_go, device=device, dtype=delta_progress.dtype),
    )  # [B, 1]

    total_progress = delta_progress.sum(dim=-1)  # [B, G]
    stopped = total_progress < dist_thresh        # broadcast to [B, G]
    violate = ~stopped                            # [B, G]

    # Fallback Mechanism: If all trajectories in a batch fail, 
    # exempt the 'relatively best' one to provide a training signal.
    all_violate = violate.all(dim=1, keepdim=True)  # [B, 1]
    
    if all_violate.any():
        # Use mean progress within early window as relative quality
        mean_progress = delta_progress.mean(dim=-1)          # [B, G]
        best_idx = mean_progress.argmin(dim=1, keepdim=True)
        
        # Create a mask for the relative winner: True where it is the best
        best_mask = torch.zeros_like(violate).scatter_(1, best_idx, True)
        
        # If all violate, only penalize those that are NOT the best
        violate = torch.where(all_violate, violate & ~best_mask, violate)

    return violate


class CaRLReturnModel:
    def __init__(self, sim_cfg):
        # Initialize the CaRL reward model
        self.reward_model = REWARD_MODELS[sim_cfg.reward_model]()

    def to(self, device):
        target = torch.device(device)
        self.reward_model.to(target)
        return self

    def get_collision_matrix(self, batch_rollout, batch_mask, time_horizon=20, v_ref: float = 5.0, alpha: float = 0.5):
        """
        Get collision matrix for the batch of rollouts.
        only keep the first collision event per trajectory.
        Parameters
        ----------
        batch_rollout : Dict
            The batch of rollouts containing ego and neighbour states.
        batch_mask : Dict
            The batch mask indicating valid trajectories.
        Returns
        -------
        collision_matrix : torch.Tensor
            Collision indicator for each trajectory.
            Shape [B, G, T].
        """
        collision_matrix = get_collision_matrix(batch_rollout, batch_mask, time_horizon)  # [B, G, T]
        collision_matrix_bool = collision_matrix.bool()
        first_collision = collision_matrix_bool & (collision_matrix_bool.to(torch.int32).cumsum(dim=-1) == 1)

        # Speed-aware scaling for the first collision event per trajectory (0–5 m/s → 1–1.5x)
        speed = batch_rollout["speed"]  # [B, G, T]
        norm_speed = torch.clamp(speed / v_ref, 0.0, 1.0)
        gain = 1.0 + alpha * norm_speed

        return first_collision.to(speed.dtype) * gain  # [B, G, T]

    def get_red_light_dev(self, delta_progress, ego_status, *, go_stop_weight: float = 0.2):
        """
        Get red-light / green-light deviation for a batch of rollouts.

        We define two types of violations:
        1) Should STOP (red) but MOVING  -> violation_stop (weight = 1.0)
        2) Should GO   (green) but STOPPED -> violation_go (weight = go_stop_weight)

        Parameters
        ----------
        delta_progress : torch.Tensor
            Per-step progress from velocity projection. Shape [B, G, T].
        ego_status : List[Dict]
            List of ego status dicts for each batch element.
            ego_status[b]["in_red_light_zone"] can be:
            - True  : in red-light controlled zone (should stop)
            - False : in green-light controlled zone (should go)
            - None  : not in any controlled zone (ignore)
        go_stop_weight : float
            Penalty weight for "should go but stopped" (default 0.2).

        Returns
        -------
        dev_matrix : torch.Tensor
            Weighted deviation score per trajectory. Shape [B, G].
            - Red&Moving contributes 1.0
            - Green&Stopped contributes go_stop_weight
            - No-zone contributes 0.0
        """
        device = delta_progress.device
        dtype = delta_progress.dtype

        raw_status = [s["in_red_light_zone"] for s in ego_status]
        front_occ = torch.tensor([s["front_occ"] for s in ego_status], device=device, dtype=torch.bool)
        front_clear = ~front_occ.unsqueeze(1)  # [B, 1]

        # Valid zone mask: only apply penalties when the zone state is known (not None). Shape [B, 1]
        has_zone_mask = torch.tensor(
            [val is not None for val in raw_status],
            device=device, dtype=torch.bool
        ).unsqueeze(1)  # [B, 1]

        # Zone type: True=Red (should stop), False=Green (should go). Shape [B, 1]
        # Note: bool(None) is False, but it will be masked out by has_zone_mask.
        is_red_zone = torch.tensor(
            [bool(val) for val in raw_status],
            device=device, dtype=torch.bool
        ).unsqueeze(1)  # [B, 1]

        # Whether each trajectory is moving. Shape [B, G]
        # When need_stop_mask=True (red), "moving=True" means stop-violation.
        is_moving = stop_violation_check(
            delta_progress,
            need_stop_mask=is_red_zone,  # broadcastable to [B, G]
        )  # [B, G] bool

        is_stopped = ~is_moving  # [B, G] bool
        is_green_zone = ~is_red_zone  # [B, 1] bool

        # Violation A: should stop (red) but moving
        violation_stop = has_zone_mask & is_red_zone & is_moving      # [B, G] bool

        # Violation B: should go (green) but stopped
        violation_go = has_zone_mask & is_green_zone & is_stopped & front_clear     # [B, G] bool

        # Weighted deviation (float) so you can directly add it as a penalty term
        dev_matrix = violation_stop.to(dtype) * 1.0 + violation_go.to(dtype) * float(go_stop_weight)  # [B, G]

        return dev_matrix

    def get_stop_sign_dev(self, delta_progress, ego_status, *, go_stop_weight: float = 0.2):
        """
        Get stop-sign deviation for a batch of rollouts.

        Two violation types:
        1) Should STOP (True) but MOVING   -> violation_stop (weight = 1.0)
        2) Should GO   (False) but STOPPED -> violation_go   (weight = go_stop_weight)

        Parameters
        ----------
        delta_progress : torch.Tensor
            Per-step progress from velocity projection. Shape [B, G, T].
        ego_status : List[Dict]
            List of ego status dicts for each batch element.
            ego_status[b]["in_stop_zone"] can be:
            - True  : within stop-sign controlled zone (should stop)
            - False : within go-permitted zone (should go)
            - None  : not in any stop-sign related zone (ignore)
        go_stop_weight : float
            Penalty weight for "should go but stopped" (default 0.2).

        Returns
        -------
        dev_matrix : torch.Tensor
            Weighted deviation score per trajectory. Shape [B, G].
            - ShouldStop&Moving contributes 1.0
            - ShouldGo&Stopped contributes go_stop_weight
            - No-zone contributes 0.0
        """
        device = delta_progress.device
        dtype = delta_progress.dtype

        raw_status = [s.get("in_stop_zone", None) for s in ego_status]
        front_occ = torch.tensor([s["front_occ"] for s in ego_status], device=device, dtype=torch.bool)
        front_clear = ~front_occ.unsqueeze(1)  # [B, 1]

        # Valid zone mask (status is not None). Shape [B, 1]
        has_zone_mask = torch.tensor(
            [val is not None for val in raw_status],
            device=device, dtype=torch.bool
        ).unsqueeze(1)  # [B, 1]

        # Zone type: True=ShouldStop, False=ShouldGo. Shape [B, 1]
        # Note: bool(None) is False but will be masked out.
        should_stop = torch.tensor(
            [bool(val) for val in raw_status],
            device=device, dtype=torch.bool
        ).unsqueeze(1)  # [B, 1]
        should_go = ~should_stop  # [B, 1]

        # Trajectory motion state. Shape [B, G]
        is_moving = stop_violation_check(
            delta_progress,
            need_stop_mask=should_stop,  # broadcastable to [B, G]
        )  # [B, G] bool
        is_stopped = ~is_moving  # [B, G]

        # Violations
        violation_stop = has_zone_mask & should_stop & is_moving   # [B, G]
        violation_go = has_zone_mask & should_go & is_stopped & front_clear     # [B, G]

        # Weighted deviation (float)
        dev_matrix = violation_stop.to(dtype) * 1.0 + violation_go.to(dtype) * float(go_stop_weight)  # [B, G]

        return dev_matrix

    def get_off_global_route(self,
        lateral_dist: torch.Tensor,   # [B, G, T]
        heading_diff: torch.Tensor,   # [B, G, T]
        on_lane_connector: torch.Tensor,  # [B, G, T] bool
        connector_off_route_max: float = 2.5,
        connector_off_route_min: float = 2.0,
        non_connector_off_route_max: float = 6.0,
        non_connector_off_route_min: float = 4.0,
        connector_heading_dev_max: float = torch.pi/6,
        connector_heading_dev_min: float = torch.pi/9,
        non_connector_heading_dev_max: float = torch.pi/3,
        non_connector_heading_dev_min: float = torch.pi/4,
        max_out_route_frame: int = 5,
        max_off_route_score: float = 3.0,
        max_extra_penalty: float = 1.0
    ):
        """
        Time-based off-global-route score with consecutive-frame logic.
        Connector frames use stricter thresholds; non-connector frames
        (on-lane or off-road) use looser thresholds.
        """

        # Use per-frame connector state to gate route/heading checks.
        device = lateral_dist.device
        dtype = lateral_dist.dtype
        connector_mask = on_lane_connector.bool()  # [B, G, T]

        connector_route_max = torch.as_tensor(connector_off_route_max, device=device, dtype=dtype)
        connector_route_min = torch.as_tensor(connector_off_route_min, device=device, dtype=dtype)
        non_connector_route_max = torch.as_tensor(non_connector_off_route_max, device=device, dtype=dtype)
        non_connector_route_min = torch.as_tensor(non_connector_off_route_min, device=device, dtype=dtype)

        connector_heading_max = torch.as_tensor(connector_heading_dev_max, device=device, dtype=dtype)
        connector_heading_min = torch.as_tensor(connector_heading_dev_min, device=device, dtype=dtype)
        non_connector_heading_max = torch.as_tensor(non_connector_heading_dev_max, device=device, dtype=dtype)
        non_connector_heading_min = torch.as_tensor(non_connector_heading_dev_min, device=device, dtype=dtype)

        def _consecutive_run_len(unsafe_mask: torch.Tensor) -> torch.Tensor:
            """Compute consecutive unsafe run length at each frame."""
            t = unsafe_mask.shape[2]
            time_idx = torch.arange(1, t + 1, device=device, dtype=torch.int32).view(1, 1, t)
            last_safe_idx = torch.cummax((~unsafe_mask).to(torch.int32) * time_idx, dim=2).values
            return torch.where(unsafe_mask, time_idx - last_safe_idx, torch.zeros_like(time_idx))

        def _unsafe_warmup_score(run_len: torch.Tensor, unsafe_mask: torch.Tensor, allowed_frames: int) -> torch.Tensor:
            """Before fail, map consecutive unsafe length to [0, 1]."""
            if allowed_frames <= 0:
                return torch.zeros_like(run_len, dtype=dtype)
            warm = run_len.to(dtype) / float(allowed_frames)
            warm = torch.clamp(warm, min=0.0, max=1.0)
            return torch.where(unsafe_mask, warm, torch.zeros_like(warm))

        def _severity_from_value(
            value_abs: torch.Tensor,
            min_v: torch.Tensor,
            max_v: torch.Tensor,
            fail_mask: torch.Tensor,
        ) -> torch.Tensor:
            """Map violation magnitude to [0, max_off_route_score], increasing with deviation."""
            eps = torch.as_tensor(1e-6, device=device, dtype=dtype)
            soft = torch.relu(value_abs - min_v) / torch.clamp(max_v - min_v, min=eps)
            score = 1.0 + soft
            return torch.where(fail_mask, torch.clamp(score, max=max_off_route_score), torch.zeros_like(score))

        def _build_channel_score(
            value_abs: torch.Tensor,
            min_v: torch.Tensor,
            max_v: torch.Tensor,
        ) -> torch.Tensor:
            """Build one violation channel with warm-up and hard-fail stages."""
            instant_fail = value_abs >= max_v
            unsafe = value_abs >= min_v
            run_len = _consecutive_run_len(unsafe)
            consecutive_fail = run_len > int(max_out_route_frame)
            fail = instant_fail | consecutive_fail
            warmup = _unsafe_warmup_score(run_len, unsafe, max_out_route_frame)
            hard = _severity_from_value(value_abs, min_v, max_v, fail)
            return torch.where(fail, hard, warmup)

        # Lateral route deviation.
        lateral_abs = lateral_dist.abs()
        route_max = torch.where(connector_mask, connector_route_max, non_connector_route_max)
        route_min = torch.where(connector_mask, connector_route_min, non_connector_route_min)
        route_score = _build_channel_score(lateral_abs, route_min, route_max)

        # Heading deviation with per-frame lane/connector thresholds.
        heading_abs = heading_diff.abs()
        heading_max = torch.where(connector_mask, connector_heading_max, non_connector_heading_max)
        heading_min = torch.where(connector_mask, connector_heading_min, non_connector_heading_min)
        heading_score = _build_channel_score(heading_abs, heading_min, heading_max)

        # Keep the stronger violation channel from lateral/heading checks.
        base_off_global_route = torch.maximum(route_score, heading_score)

        # If all candidates are already laterally out of route at t=0,
        # add a bounded relative-excess term to keep ranking among "all bad" candidates.
        t0_out_of_route = lateral_abs[:, :, 0] >= route_max[:, :, 0]          # [B, G]
        apply_extra = t0_out_of_route.all(dim=1, keepdim=True).unsqueeze(-1)  # [B, 1, 1]

        eps = torch.as_tensor(1e-6, device=device, dtype=dtype)

        # Absolute lateral excess ratio against the route boundary.
        raw_rel_excess = torch.relu(lateral_abs - route_max) / torch.clamp(route_max, min=eps)  # [B, G, T]

        # Logarithmic extra penalty that grows with the excess ratio, but is capped by max_extra_penalty.
        extra_lateral_penalty = max_extra_penalty * torch.log1p(raw_rel_excess) * apply_extra.to(dtype)

        # Final score range: [0, max_off_route_score + max_extra_penalty].
        return base_off_global_route + extra_lateral_penalty  # [B, G, T]

    def build_reward_inputs(self, batch_data, batch_mask, batch_rollout):
        """
        Compute the rollout return for the batch of rollouts.
        Parameters
        ----------
        batch_data : Dict
            The batch data containing ego status, global route, map polygons, etc.
        batch_mask : Dict
            The batch mask indicating valid trajectories.
        batch_rollout : torch.Tensor
            The batch of rollouts. Shape [B, G, T, 2].
        Returns
        -------
        return inputs : Dict
            A dictionary containing all the necessary inputs for reward computation.
        """
        ego_status = batch_data['ego_status']          # List[Dict], len B

        # global route related
        progress, delta_progress, lateral_dist, heading_diff = get_delta_progress_matrix(batch_data, batch_mask, batch_rollout)

        # route geometry matrix
        center_dev_ratio, opposite_lane, emergency_lane, off_road, on_lane_connector = get_route_geometry_matrix(batch_data, batch_rollout, lateral_dist)
        
        # global route deviation
        global_dev_ratio, heading_dev_ratio = get_progress_matrix(lateral_dist, heading_diff)
        off_global_route = self.get_off_global_route(lateral_dist, heading_diff, on_lane_connector)
        
        # emergency mask
        emergency_mask = torch.tensor(
            [bool(status["emergency"]) for status in ego_status],
            device=emergency_lane.device,
            dtype=torch.bool,
        )[:, None, None]  # [B, 1, 1]

        # ignore global-route constraints under emergency
        # emergency_mask: [B, 1, 1] to broadcast over [B, G, T]
        global_dev_ratio = global_dev_ratio.masked_fill(emergency_mask, 0.0)
        heading_dev_ratio = heading_dev_ratio.masked_fill(emergency_mask, 0.0)
        opposite_lane = opposite_lane.masked_fill(emergency_mask, 0.0)

        # delta of dev ratios
        delta_global_dev_ratio = torch.diff(global_dev_ratio, dim=2, prepend=global_dev_ratio[:, :, :1])
        delta_center_dev_ratio = torch.diff(center_dev_ratio, dim=2, prepend=center_dev_ratio[:, :, :1])
        delta_heading_dev_ratio = torch.diff(heading_dev_ratio, dim=2, prepend=heading_dev_ratio[:, :, :1])
        
        # collision / red light / stop sign / matrices
        collision = self.get_collision_matrix(batch_rollout, batch_mask)
        red_light_dev = self.get_red_light_dev(delta_progress, ego_status)
        stop_sign_dev = self.get_stop_sign_dev(delta_progress, ego_status)
        
        reward_inputs = {
            "delta_progress_matrix": delta_progress,     # [B, G, T]
            "global_dev_ratio_matrix": global_dev_ratio, # [B, G, T]
            "center_dev_ratio_matrix": center_dev_ratio, # [B, G, T]
            "heading_dev_ratio_matrix": heading_dev_ratio, # [B, G, T]
            "delta_global_dev_ratio_matrix": delta_global_dev_ratio, # [B, G, T]
            "delta_center_dev_ratio_matrix": delta_center_dev_ratio, # [B, G, T]
            "delta_heading_dev_ratio_matrix": delta_heading_dev_ratio, # [B, G, T]
            "off_road_matrix": off_road,                 # [B, G, T]
            "opposite_lane_matrix": opposite_lane,       # [B, G, T]
            "emergency_lane_matrix": emergency_lane,     # [B, G, T]
            "off_global_route_matrix": off_global_route, # [B, G, T]
            "collision_matrix": collision,               # [B, G, T]
            "red_light_dev_matrix": red_light_dev,       # [B, G]
            "stop_sign_dev_matrix": stop_sign_dev,       # [B, G]
        }

        return reward_inputs

    def get_rollout_return(self,
            delta_progress_matrix,          # [B, G, T]
            global_dev_ratio_matrix,        # [B, G, T]
            center_dev_ratio_matrix,        # [B, G, T]
            heading_dev_ratio_matrix,       # [B, G, T]
            delta_global_dev_ratio_matrix,  # [B, G, T]
            delta_center_dev_ratio_matrix,  # [B, G, T]
            delta_heading_dev_ratio_matrix, # [B, G, T]
            off_road_matrix,                # [B, G, T]
            opposite_lane_matrix,           # [B, G, T]
            emergency_lane_matrix,          # [B, G, T]
            off_global_route_matrix,        # [B, G, T]
            collision_matrix,               # [B, G, T]
            red_light_dev_matrix,           # [B, G]
            stop_sign_dev_matrix,           # [B, G]
            gamma=0.98,
        ):
        """
        Fully vectorised replacement for the nested-loop implementation.
        Operates entirely on tensors (CPU or CUDA) with no Python loops.
        Parameters
        ----------
        delta_progress_matrix : torch.Tensor
            Progress made along the route at each timestep.
            Shape [B, G, T].
        global_dev_ratio_matrix : torch.Tensor
            Global deviation ratio at each timestep.
            Shape [B, G, T].
        center_dev_ratio_matrix : torch.Tensor
            Center lateral deviation ratio at each timestep.
            Shape [B, G, T].
        heading_dev_ratio_matrix : torch.Tensor
            Center heading deviation ratio at each timestep.
            Shape [B, G, T].
        delta_global_dev_ratio_matrix : torch.Tensor
            Change in global deviation ratio at each timestep.
            Shape [B, G, T].
        delta_center_dev_ratio_matrix : torch.Tensor
            Change in center lateral deviation ratio at each timestep.
            Shape [B, G, T].
        delta_heading_dev_ratio_matrix : torch.Tensor
            Change in center heading deviation ratio at each timestep.
            Shape [B, G, T].
        off_road_matrix : torch.Tensor
            Off-road indicator at each timestep.
            Shape [B, G, T].
        opposite_lane_matrix : torch.Tensor
            Opposite lane indicator at each timestep.
            Shape [B, G, T].
        emergency_lane_matrix : torch.Tensor
            Emergency lane indicator at each timestep.
            Shape [B, G, T].
        off_global_route_matrix : torch.Tensor
            Off global route indicator at each timestep.
            Shape [B, G, T].
        collision_matrix : torch.Tensor
            Collision indicator at each timestep.
            Shape [B, G, T].
        red_light_dev_matrix : torch.Tensor
            Red light violation indicator per trajectory.
            Shape [B, G].
        stop_sign_dev_matrix : torch.Tensor
            Stop sign violation indicator per trajectory.
            Shape [B, G].
        gamma : float
            Discount factor for the rewards. Default is 0.98.
        Returns
        -------
        rewards : torch.Tensor
            The computed rewards for each trajectory in the rollout.
            Shape [B, G]. Each element is the sum of discounted rewards for a trajectory.
        """

        device = delta_progress_matrix.device
        B, G, T = delta_progress_matrix.shape

        # 1) dense reward for every [b, g, t]
        rewards = self.reward_model.get_reward_tensor(
            delta_progress=delta_progress_matrix,                   # [B, G, T]
            global_dev_ratio=global_dev_ratio_matrix,               # [B, G, T]
            center_dev_ratio=center_dev_ratio_matrix,               # [B, G, T]
            heading_dev_ratio=heading_dev_ratio_matrix,             # [B, G, T]
            delta_global_dev_ratio=delta_global_dev_ratio_matrix,   # [B, G, T]
            delta_center_dev_ratio=delta_center_dev_ratio_matrix,   # [B, G, T]
            delta_heading_dev_ratio=delta_heading_dev_ratio_matrix, # [B, G, T]
            off_road=off_road_matrix,                               # [B, G, T]
            opposite_lane=opposite_lane_matrix,                     # [B, G, T]
            emergency_lane=emergency_lane_matrix,                   # [B, G, T]
            off_global_route=off_global_route_matrix,               # [B, G, T]
            collision=collision_matrix,                             # [B, G, T]
            red_light_dev=red_light_dev_matrix,                     # [B, G]
            stop_sign_dev=stop_sign_dev_matrix,                     # [B, G]
        )  # (B, G, T)

        # 2) apply discount factors γ^t
        gamma_pow = torch.pow(
            torch.as_tensor(gamma, dtype=rewards.dtype, device=device),
            torch.arange(T, dtype=rewards.dtype, device=device)
        ).view(1, 1, T)                 # (1, 1, T)
        rewards = rewards * gamma_pow   # (B, G, T)

        # 3) return for each trajectory
        return rewards.sum(dim=2)                          # [B, G]

    def compute_batch_return(self, batch_data, batch_mask, batch_rollout):
        reward_inputs = self.build_reward_inputs(
            batch_data, batch_mask, batch_rollout
        )

        batch_rollout_return = self.get_rollout_return(
            **reward_inputs
        )  # [B, G]

        return batch_rollout_return