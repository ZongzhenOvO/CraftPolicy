import carla
import numpy as np

from rift.ego.route_planner.route_planner import EgoRoutePlanner
from rift.gym_carla.reward.reward_model import GigaFlowRewardModel
from rift.scenario.carla_data_provider import CarlaDataProvider



class EgoGigaFlowReward:
    def __init__(self, route_planner):
        """
        Dense reward model from gigaflow.
        """
        self.route_planner: EgoRoutePlanner = route_planner
        self.map = CarlaDataProvider.get_map()
        self.reward_model = GigaFlowRewardModel()

    def reset(self) -> None:
        """No internal state to reset; reward computation is stateless."""
        pass

    def get_reward(self, ego, ego_status):
        """
            Compute the Dense Reward.
        """        
        transform = CarlaDataProvider.get_transform(ego)
        boundary_wp = self.map.get_waypoint(transform.location, project_to_road=False, lane_type=carla.LaneType.Driving)

        delta_dis, delta_angle = self.get_delta_info(transform)
        offroad = int(boundary_wp is None)
        collision = int(ego_status['collide'])
        
        # processed data
        state = CarlaDataProvider.get_current_state(ego)
        speed = state.dynamic_car_state.speed
        acc = state.dynamic_car_state.acceleration
        angular_speed = 0.0 
        angular_acc = 0.0  # no API to get the angular acceleration, assumed to be 0

        total_reward = self.reward_model.get_reward(delta_dis, delta_angle, speed, acc, angular_speed, angular_acc, collision, offroad)
        
        return total_reward

    def get_delta_info(self, transform):
        # ego pose in right-hand coordinate
        ego_pos = np.array([transform.location.x, -transform.location.y], dtype=np.float32)
        ego_ang = -np.deg2rad(transform.rotation.yaw)

        # reference line: [N, 3] -> (x, y, yaw)
        route = self.route_planner.get_init_global_route()
        
        ref_pos, ref_ang = route[:, :2], route[:, 2]

        # nearest reference point (same as torch.cdist argmin)
        dists = np.linalg.norm(ref_pos - ego_pos, axis=1)
        idx = np.argmin(dists)
        p, a = ref_pos[idx], ref_ang[idx]

        # heading error (wrap to (–π, π])
        d = ego_ang - a
        delta_angle = np.arctan2(np.sin(d), np.cos(d))

        # signed lateral distance (left +, right –)
        rel = ego_pos - p
        delta_dis = -(rel[0] * np.sin(a) - rel[1] * np.cos(a))

        return float(delta_dis), float(delta_angle)

