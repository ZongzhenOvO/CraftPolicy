import carla
import numpy as np

from rift.cbv.planning.route_planner.route_planner import CBVRoutePlanner
from rift.gym_carla.reward.reward_model import GigaFlowRewardModel
from rift.scenario.carla_data_provider import CarlaDataProvider



class CBVGigaFlowReward:
    def __init__(self, route_planner):
        """
        Dense reward model from gigaflow.
        """
        self.route_planner: CBVRoutePlanner = route_planner
        self.map = CarlaDataProvider.get_map()
        self.reward_model = GigaFlowRewardModel()

    def get_reward(self, CBV, collision):
        """
            Compute the Dense Reward.
        """        
        loc = CarlaDataProvider.get_location(CBV)
        boundary_wp = self.map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Driving)

        delta_dis, delta_angle = self.get_delta_info(CBV)
        offroad = int(boundary_wp is None)
        collision = int(collision)
        
        # processed data
        state = CarlaDataProvider.get_current_state(CBV)
        speed = state.dynamic_car_state.speed
        acc = state.dynamic_car_state.acceleration
        angular_speed = 0.0 
        angular_acc = 0.0  # no API to get the angular acceleration, assumed to be 0

        total_reward = self.reward_model.get_reward(delta_dis, delta_angle, speed, acc, angular_speed, angular_acc, collision, offroad)
        
        return total_reward
    
    def get_delta_info(self, CBV):
        n_points = 120
        reference_lines = self.route_planner.get_reference_line(CBV)
        ref_pos = np.zeros((len(reference_lines), n_points, 2), dtype=np.float64)  # [R, 120, 2]
        ref_angle = np.zeros((len(reference_lines), n_points), dtype=np.float64)  # [R, 120,]
        ref_valid_mask = np.zeros((len(reference_lines), n_points), dtype=np.bool_)  # [R, 120,]
        
        CBV_trans = CarlaDataProvider.get_transform(CBV)
        CBV_angle = -np.deg2rad(CBV_trans.rotation.yaw)
        CBV_pos = np.array([CBV_trans.location.x, -CBV_trans.location.y])

        for i, line in enumerate(reference_lines):
            subsample = line[::4]
            if len(subsample) < 2:
                subsample = line[:2]
            subsample = subsample[:n_points + 1]
            n_valid = len(subsample)
            ref_pos[i, : n_valid - 1] = subsample[:-1, :2]
            ref_angle[i, : n_valid - 1] = subsample[:-1, 2]
            ref_valid_mask[i, : n_valid - 1] = True
        
        valid_points = ref_pos[ref_valid_mask]  # [N_valid, 2]
        valid_angles = ref_angle[ref_valid_mask]  # [N_valid,]

        if len(valid_points) == 0:
            # no valid points
            delta_dis = 0.0
            delta_angle = 0.0
        else:
            distances = np.linalg.norm(valid_points - CBV_pos, axis=1)  # [N_valid,]
            # find the closest index
            min_dist_idx = np.argmin(distances)
            closest_pos = valid_points[min_dist_idx]  # [2,]
            closest_angle = valid_angles[min_dist_idx]  # [1,]

            delta_angle = CBV_angle - closest_angle
            delta_angle = np.arctan2(np.sin(delta_angle), np.cos(delta_angle))

            rel_pos = CBV_pos - closest_pos
            tangent_dir = np.array([np.cos(closest_angle), np.sin(closest_angle)])
            delta_dis = -np.cross(rel_pos, tangent_dir)

        return abs(delta_dis), abs(delta_angle)
    


