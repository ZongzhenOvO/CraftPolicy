import carla
from rift.cbv.planning.route_planner.route_planner import CBVRoutePlanner
from rift.gym_carla.reward.reward_model import SparseRewardModel
from rift.scenario.carla_data_provider import CarlaDataProvider


class CBVSparseReward:
    def __init__(self, route_planner):
        """
        Sparse infraction-based reward model.
        """
        self.route_planner: CBVRoutePlanner = route_planner
        self.map = CarlaDataProvider.get_map()
        self.reward_model = SparseRewardModel()
    
    def get_reward(self, CBV, collision):
        """
            Compute the Sparse Reward.
        """
        loc = CarlaDataProvider.get_location(CBV)
        boundary_wp = self.map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Driving)
        
        offroad = int(boundary_wp is None)
        collision = int(collision)

        total_reward = self.reward_model.get_reward(collision, offroad)

        return total_reward
