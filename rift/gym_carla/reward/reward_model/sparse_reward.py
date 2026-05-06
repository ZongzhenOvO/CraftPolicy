import torch


class SparseRewardModel:
    def __init__(self):
        """
        Sparse infraction-based reward model.
        """
        self.params = self._sample_params()
        self.device = torch.device('cpu')
        self.params_tensor = {k: torch.tensor(v, dtype=torch.float64, device=self.device)
            for k, v in self.params.items()}
    
    def to(self, device):
        target = torch.device(device)
        if target == self.device:
            return self
        self.device = target
        self.params_tensor = {k: v.to(target) for k, v in self.params_tensor.items()}
        return self

    def _sample_params(self):
        """
        Sample hyperparameters.
        """
        return {
            # success bonus
            "route_completed": 80.0,

            # terminal penalties (must dominate short-term gain)
            "term_collision": 50.0,
            "term_route_dev": 50.0,
            "term_red_light": 40.0,
            "term_stop_sign": 30.0,
        }
    
    def get_reward(self,
            route_completed,        
            run_red_light,
            run_stop_sign,
            route_deviation,
            collision
        ):
        """
            Compute the Sparse Reward.
        """
        reward = 0.0
        # 1) success bonus
        reward += route_completed * self.params["route_completed"]
        # 2) terminal penalties (graded; must dominate short-term gains)
        reward -= collision * self.params["term_collision"]
        reward -= route_deviation * self.params["term_route_dev"]
        reward -= run_red_light * self.params["term_red_light"]
        reward -= run_stop_sign * self.params["term_stop_sign"]

        return reward
    
    def get_reward_tensor(
        self,
        *args,
        **kwargs
    ) -> torch.Tensor:
        """
        Sparse reward does NOT support forward-simulation reward computation.

        This function exists ONLY for interface alignment with dense reward models.
        Any attempt to call it indicates a misuse of sparse reward in forward rollout.
        """
        raise NotImplementedError("[SparseReward] Forward-simulation reward is not supported.")
    
    def get_params(self):
        """
        Return the current hyperparameters of the reward model.
        """
        return self.params