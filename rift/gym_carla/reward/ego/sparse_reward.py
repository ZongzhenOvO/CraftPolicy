import carla

from rift.ego.route_planner.route_planner import EgoRoutePlanner
from rift.gym_carla.reward.reward_model import SparseRewardModel
from rift.scenario.carla_data_provider import CarlaDataProvider
from rift.util.nuplan_state_utils import CarlaAgentState


class EgoSparseReward:
    def __init__(self, route_planner):
        """
        Sparse infraction-based reward model.
        """
        self.route_planner: EgoRoutePlanner = route_planner
        self.reward_model = SparseRewardModel()

    def reset(self) -> None:
        """No internal state to reset; reward computation is stateless."""
        pass

    def get_reward(self, ego, ego_status, speed_threshold=0.1):
        """
            Compute the Sparse Reward.
        """
        state: CarlaAgentState = CarlaDataProvider.get_current_state(ego)
        ego_vel = state.agent_state.velocity.magnitude()
        # success flag
        route_completed = int(ego_status['route_completed'])
        
        ## hard penalties
        # 1. Traffic light violation logic
        zone_rl = ego_status['in_red_light_zone']
        run_red_light = 0 if zone_rl is None else int(zone_rl == (ego_vel > speed_threshold))
        # 2. Stop sign violation logic
        zone_ss = ego_status['in_stop_zone']
        run_stop_sign = 0 if zone_ss is None else int(zone_ss == (ego_vel > speed_threshold))
        # 3. route deviation
        route_deviation = int(ego_status['route_deviation'])
        # 4. collision
        collision = int(ego_status['collide'])

        total_reward = self.reward_model.get_reward(
            route_completed=route_completed,
            run_red_light=run_red_light,
            run_stop_sign=run_stop_sign,
            route_deviation=route_deviation,
            collision=collision
        )

        return total_reward