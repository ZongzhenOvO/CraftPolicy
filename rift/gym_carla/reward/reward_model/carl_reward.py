import torch
import math


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class CaRLRewardModel:
    def __init__(self):
        """
        Dense reward model from CaRL.
        """
        # Two parameter sets: closed-loop (env) and forward-sim (planning). Start identical.
        self._sample_params()
        self.device = torch.device("cpu")
        self.params_tensor_closed_loop = self._tensorize_params(self.params_closed_loop, self.device)
        self.params_tensor_forward_sim = self._tensorize_params(self.params_forward_sim, self.device)


    def to(self, device):
        target = torch.device(device)
        if target == self.device:
            return self
        self.device = target
        self.params_tensor_closed_loop = {k: v.to(target) for k, v in self.params_tensor_closed_loop.items()}
        self.params_tensor_forward_sim = {k: v.to(target) for k, v in self.params_tensor_forward_sim.items()}
        return self

    def _tensorize_params(self, params, device):
        return {k: torch.tensor(v, dtype=torch.float64, device=device) for k, v in params.items()}

    def sync_param_tensors(self):
        """Rebuild tensor copies after mutating the parameter dictionaries."""
        self.params_tensor_closed_loop = self._tensorize_params(self.params_closed_loop, self.device)
        self.params_tensor_forward_sim = self._tensorize_params(self.params_forward_sim, self.device)
    
    def _sample_params(self):
        """
        Sample hyperparameters.
        """
        self.params_closed_loop = {
            # delta_progress range
            "dp_min": 0.0,
            "dp_max": 1.2,

            # progress shaping
            "w_prog": 5.0,

            # additive dev weights
            "w_g": 3.0,               # global deviation weight
            "w_c": 1.0,               # centerline deviation weight
            "w_h": 2.0,               # heading deviation weight

            "efficiency_floor": 0.1,    # minimum efficiency multiplier

            # correction shaping (delta dev)
            "ddev_clip": 0.10,        # clip delta dev per step to prevent score hacking / abnormal jumps
            "k_g": 0.4,
            "k_c": 0.2,
            "k_h": 0.3,
            "correction_apply_thresh_global": 0.1,
            "correction_apply_thresh_center": 0.1,
            "corr_clip": 0.5,         # clip total correction magnitude

            # hard safety cost (step-wise)
            "cost_off_road": 5.0,
            "cost_opposite_lane": 1.0,
            "cost_off_global_route": 4.0,
            "cost_emergency_lane": 3.0,
            "cost_red_light": 6.0,
            "cost_stop_sign": 6.0,

            # success reward
            "reward_completed": 20.0,

            # terminal penalties (must dominate short-term gain)
            "term_collision": 30.0,
            "term_route_dev": 30.0,
        }

        self.params_forward_sim = {
            # delta_progress range
            "dp_min": 0.0,
            "dp_max": 1.2,

            # progress shaping
            "w_prog": 8.0,

            # additive dev weights
            "w_g": 3.0,               # global deviation weight
            "w_c": 0.8,               # centerline deviation weight
            "w_h": 2.0,               # heading deviation weight

            "efficiency_floor": 0.0,    # minimum efficiency multiplier

            # correction shaping (delta dev)
            "ddev_clip": 0.10,        # clip delta dev per step to prevent score hacking / abnormal jumps
            "k_g": 0.4,
            "k_c": 0.2,
            "k_h": 0.4,
            "correction_apply_thresh_global": 0.08,
            "correction_apply_thresh_center": 0.08,
            "corr_clip": 0.5,         # clip total correction magnitude

            # hard safety cost (step-wise)
            "cost_off_road": 1.5,
            "cost_opposite_lane": 0.1,
            "cost_off_global_route": 1.5,
            "cost_emergency_lane": 1.0,

            # terminal penalties (must dominate short-term gain)
            "term_collision": 40.0,
            "term_route_dev": 40.0,
            "term_red_light": 40.0,
            "term_stop_sign": 40.0,
        }

    def get_reward(self, 
            delta_progress,
            global_dev_ratio,
            center_dev_ratio,
            heading_dev_ratio,
            delta_global_dev_ratio,
            delta_center_dev_ratio,
            delta_heading_dev_ratio,
            off_road,
            opposite_lane,
            emergency_lane,
            off_global_route,
            route_completed,
            run_red_light,
            run_stop_sign,
            route_deviation,
            collision
        ):
        """
            Compute the Dense Reward.
        """
        params = self.params_closed_loop
        # 1) progress (anti-hack)
        dp = _clamp(float(delta_progress), params["dp_min"], params["dp_max"])
        dp_norm = dp / params["dp_max"]
        progress_reward = params["w_prog"] * dp_norm

        # 2) soft geometry penalty (stable gradient; tolerant to tiny transients)
        eff_g = math.exp(-params["w_g"] * global_dev_ratio)
        eff_c = math.exp(-params["w_c"] * center_dev_ratio)
        eff_h = math.exp(-params["w_h"] * heading_dev_ratio)
        
        efficiency = eff_g * eff_c * eff_h
        efficiency = max(efficiency, params["efficiency_floor"])
        effective_progress = progress_reward * efficiency

        # 3) correction shaping (reward "coming back"; clipped to avoid oscillation gaming)
        delta_global_dev = _clamp(float(delta_global_dev_ratio), -params["ddev_clip"], params["ddev_clip"])
        delta_center_dev = _clamp(float(delta_center_dev_ratio), -params["ddev_clip"], params["ddev_clip"])
        delta_heading_dev = _clamp(float(delta_heading_dev_ratio), -params["ddev_clip"], params["ddev_clip"])
        correction_reward = 0.0
        if global_dev_ratio > params["correction_apply_thresh_global"]:
            correction_reward += params["k_g"] * (-delta_global_dev)
        if center_dev_ratio > params["correction_apply_thresh_center"]:
            correction_reward += params["k_c"] * (-delta_center_dev)
        if heading_dev_ratio > params["correction_apply_thresh_center"]:
            correction_reward += params["k_h"] * (-delta_heading_dev)
        correction_reward = _clamp(correction_reward, -params["corr_clip"], params["corr_clip"])
        correction_reward *= (0.5 + 0.5 * dp_norm)

        # 4) hard-safety cost
        safety_cost = params["cost_off_road"] * float(off_road) + \
                params["cost_opposite_lane"] * float(opposite_lane) + \
                params["cost_off_global_route"] * float(off_global_route) + \
                params["cost_emergency_lane"] * float(emergency_lane) + \
                params["cost_red_light"] * float(run_red_light) + \
                params["cost_stop_sign"] * float(run_stop_sign)

        reward = effective_progress + correction_reward - safety_cost

        # 5) success bonus
        reward += route_completed * params["reward_completed"]

        # 6) terminal penalties (graded; must dominate short-term gains)
        reward -= collision * params["term_collision"]
        reward -= route_deviation * params["term_route_dev"]

        return reward
    
    def get_reward_tensor(self,
        delta_progress: torch.Tensor,          # [B, G, T]
        global_dev_ratio: torch.Tensor,        # [B, G, T]
        center_dev_ratio: torch.Tensor,        # [B, G, T]
        heading_dev_ratio: torch.Tensor,       # [B, G, T]
        delta_global_dev_ratio: torch.Tensor,  # [B, G, T]  (dev_t - dev_{t-1})
        delta_center_dev_ratio: torch.Tensor,  # [B, G, T]  (dev_t - dev_{t-1})
        delta_heading_dev_ratio: torch.Tensor, # [B, G, T]  (dev_t - dev_{t-1})
        off_road: torch.Tensor,                # [B, G, T]
        opposite_lane: torch.Tensor,           # [B, G, T]
        emergency_lane: torch.Tensor,          # [B, G, T]
        off_global_route: torch.Tensor,        # [B, G, T]
        collision: torch.Tensor,               # [B, G, T]
        red_light_dev: torch.Tensor,           # [B, G]     (bool)
        stop_sign_dev: torch.Tensor,           # [B, G]     (bool)
    ) -> torch.Tensor:
        """
        Vectorized reward for forward-simulation rollouts.

        Matches get_reward() for all non-terminal components; terminal penalties
        are applied in a vectorized manner (see below).
        """
        params = self.params_tensor_forward_sim  # ensure all scalars here are 0-d tensors on correct device/dtype

        # 1) progress (anti-hack)
        dp = torch.clamp(delta_progress, min=params["dp_min"], max=params["dp_max"])              # [B,G,T]
        dp_norm = dp / params["dp_max"].clamp_min(1e-6)                                       # [B,G,T]
        progress_reward = params["w_prog"] * dp_norm                                         # [B,G,T]

        # 2) soft geometry penalty (stable, exp form like scalar get_reward)
        eff_g = torch.exp(-params["w_g"] * global_dev_ratio)
        eff_c = torch.exp(-params["w_c"] * center_dev_ratio)
        eff_h = torch.exp(-params["w_h"] * heading_dev_ratio)
        eff = eff_g * eff_c * eff_h
        eff = torch.maximum(eff, params["efficiency_floor"].to(eff.dtype))
        effective_progress = progress_reward * eff

        # 3) correction shaping (reward coming back)
        d_g = torch.clamp(delta_global_dev_ratio, min=-params["ddev_clip"], max=params["ddev_clip"])
        d_c = torch.clamp(delta_center_dev_ratio, min=-params["ddev_clip"], max=params["ddev_clip"])
        d_h = torch.clamp(delta_heading_dev_ratio, min=-params["ddev_clip"], max=params["ddev_clip"])

        corr = torch.zeros_like(progress_reward)
        mask_g = global_dev_ratio > params["correction_apply_thresh_global"]
        mask_c = center_dev_ratio > params["correction_apply_thresh_center"]
        mask_h = heading_dev_ratio > params["correction_apply_thresh_center"]

        corr = corr + mask_g.to(corr.dtype) * (params["k_g"] * (-d_g))
        corr = corr + mask_c.to(corr.dtype) * (params["k_c"] * (-d_c))
        corr = corr + mask_h.to(corr.dtype) * (params["k_h"] * (-d_h))

        corr = torch.clamp(corr, min=-params["corr_clip"], max=params["corr_clip"])             # [B,G,T]
        corr = corr * (0.5 + 0.5 * dp_norm)

        # 4) route-safety cost (additive, like scalar get_reward)
        route_safety_cost = params["cost_off_road"] * off_road.to(progress_reward.dtype) + \
                    params["cost_opposite_lane"] * opposite_lane.to(progress_reward.dtype) + \
                    params["cost_off_global_route"] * off_global_route.to(progress_reward.dtype) + \
                    params["cost_emergency_lane"] * emergency_lane.to(progress_reward.dtype)

        # 5) collision cost
        collision_cost = params["term_collision"] * collision.to(progress_reward.dtype)   # [B,G,T]

        reward = effective_progress + corr - route_safety_cost - collision_cost

        # 5) terminal penalties (vectorized handling)
        # Apply route/red/stop at t=-1;
        reward[:, :, 0] = reward[:, :, 0] - (
            params["term_red_light"] * red_light_dev.to(reward.dtype)
            + params["term_stop_sign"] * stop_sign_dev.to(reward.dtype)
        )

        return reward
    
    def get_params(self):
        """
        Return the current hyperparameters of the reward model.
        """
        return self.params