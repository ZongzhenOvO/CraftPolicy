from rift.cbv.planning.route_planner.route_planner import CBVRoutePlanner


class CBVNoneReward:
    def __init__(self, route_planner):
        """
        None reward model.
        """
        self.route_planner: CBVRoutePlanner = route_planner
        self.params = self._sample_params()
    
    def _sample_params(self):
        """
        Sample hyperparameters.
        """
        return None
    
    def get_reward(self, CBV, collision):
        return 0
    
    def get_params(self):
        """
        Return the current hyperparameters of the reward model.
        """
        return self.params

