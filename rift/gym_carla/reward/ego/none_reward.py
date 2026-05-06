from rift.ego.route_planner.route_planner import EgoRoutePlanner


class EgoNoneReward:
    def __init__(self, route_planner):
        """
        None reward model.
        """
        self.route_planner: EgoRoutePlanner = route_planner
        self.params = self._sample_params()

    def reset(self) -> None:
        """No internal state to reset; reward computation is stateless."""
        pass
    
    def _sample_params(self):
        """
        Sample hyperparameters.
        """
        return None

    def get_reward(self, ego, ego_status):
        """
            Compute the None Reward.
        """
        return 0
    
    def get_params(self):
        """
        Return the current hyperparameters of the reward model.
        """
        return self.params
