import torch


class CorrectiveRewardModel:
    """Step-wise corrective reward based on critical metric risk."""

    def __init__(self) -> None:
        self.params = self._sample_params()
        self.device = torch.device("cpu")
        self.params_tensor = {
            k: torch.tensor(v, dtype=torch.float64, device=self.device) for k, v in self.params.items()
        }

    def to(self, device):
        target = torch.device(device)
        if target == self.device:
            return self
        self.device = target
        self.params_tensor = {k: v.to(target) for k, v in self.params_tensor.items()}
        return self

    def _sample_params(self):
        """Sample hyperparameters (defaults)."""
        return {
            "cost_off_road": 0.5,
            "cost_emergency_lane": 0.2,
            "cost_off_global_route": 0.5,
            "cost_red_light": 2.0,
            "cost_stop_sign": 2.0,
            "cost_collision": 5.0,
        }

    def get_reward(self,
        off_road: float,
        emergency_lane: float,
        off_global_route: float,
        run_red_light: float, 
        run_stop_sign: float, 
        collision: float
    ) -> float:
        """
        Compute per-step corrective reward.
        """
        # geometry-based costs
        geometry_cost = self.params["cost_off_road"] * float(off_road) + \
                        self.params["cost_emergency_lane"] * float(emergency_lane) + \
                        self.params["cost_off_global_route"] * float(off_global_route)
        
        # traffic rule violation costs
        traffic_rule_cost = self.params["cost_red_light"] * float(run_red_light) + \
                            self.params["cost_stop_sign"] * float(run_stop_sign)
        
        # collision cost
        collision_cost = self.params["cost_collision"] * float(collision)

        reward = - geometry_cost - traffic_rule_cost - collision_cost

        return reward

    def get_params(self):
        """Return current hyperparameters."""
        return self.params
