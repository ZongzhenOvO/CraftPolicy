from rift.ego.route_planner.route_planner import EgoRoutePlanner
from rift.util.nuplan_state_utils import CarlaAgentState
from rift.scenario.carla_data_provider import CarlaDataProvider
from rift.gym_carla.reward.criteria.route_geometry import get_route_geometry
from rift.gym_carla.reward.reward_model.corrective_reward import CorrectiveRewardModel


class EgoCorrectiveReward:
    """corrective reward computed during rollout."""

    def __init__(self, route_planner):
        self.route_planner: EgoRoutePlanner = route_planner
        self.map_api = CarlaDataProvider.get_map_api()
        self.reward_model = CorrectiveRewardModel()

        # reset parameters
        self.reset()

        # Track recent off-route frames for cumulative violation logic
        self.connector_off_route_max = 3.0
        self.connector_off_route_min = 2.5
        self.max_out_route_frame = 5


    def reset(self):
        self.unsafe_frame_count = 0


    def process_progress_info(self, progress_info, on_lane_connector):
        """
        Process progress info to compute delta progress and global deviation ratio.
        """
        delta_progress, lateral_dist, heading_diff = progress_info

        # Off-global-route lateral deviation is enabled on connectors only.
        if on_lane_connector and abs(lateral_dist) >= self.connector_off_route_max:
            off_global_route = 1
        elif on_lane_connector and abs(lateral_dist) >= self.connector_off_route_min:
            self.unsafe_frame_count += 1
            off_global_route = int(self.unsafe_frame_count > self.max_out_route_frame)
        else:
            self.unsafe_frame_count = 0
            off_global_route = 0

        return off_global_route


    def get_reward(
        self,
        ego,
        ego_status,
        speed_threshold_stop: float = 0.1,
        speed_threshold_go: float = 2.0,
        go_stop_weight: float = 0.2,
        go_pass_bonus_weight: float = 0.05,
    ):
        """
            Compute the Dense Reward.
        """
        ego_state: CarlaAgentState = CarlaDataProvider.get_current_state(ego)
        ego_vel = ego_state.agent_state.velocity.magnitude()

        ## soft penalties
        delta_progress, lateral_dist, heading_diff = self.route_planner.get_route_progress()
        progress_info = (delta_progress, abs(lateral_dist), abs(heading_diff))
        
        # route geometry (violation ratio, off road, opposite lane)
        global_route_lane_dirs = self.route_planner.get_route_lane_dirs()
        global_route_lane_ids = self.route_planner.get_route_lane_ids()
        _, off_road, _, emergency_lane, on_lane_connector = get_route_geometry(
            ego_state, global_route_lane_dirs, global_route_lane_ids, ego_status, progress_info, ego_vel, self.map_api
        )

        # delta progress
        off_global_route = self.process_progress_info(progress_info, on_lane_connector)

        ## hard penalties
        front_occ = ego_status['front_occ']
        front_clear = not front_occ

        # -------------------- Traffic light --------------------
        zone_rl = ego_status["in_red_light_zone"]
        if zone_rl is None:
            run_red_light = 0.0
        else:
            if zone_rl:  # should STOP (red light zone)
                thr = speed_threshold_stop
                run_red_light = float(ego_vel > thr)  # should stop but moving
            else:        # should GO (go-permitted zone)
                thr = max(float(speed_threshold_go), 1e-6)
                if front_clear:
                    # Continuous piecewise-linear score around `thr`:
                    # speed < thr  -> positive penalty (should-go but too slow)
                    # speed > thr  -> small negative bonus (should-go and moving)
                    speed_ratio = ego_vel / thr
                    go_stop_penalty = go_stop_weight * max(0.0, 1.0 - speed_ratio)
                    go_pass_bonus = go_pass_bonus_weight * min(max(speed_ratio - 1.0, 0.0), 1.0)
                    run_red_light = go_stop_penalty - go_pass_bonus
                else:
                    run_red_light = 0.0

        # -------------------- Stop sign --------------------
        zone_ss = ego_status["in_stop_zone"]
        if zone_ss is None:
            run_stop_sign = 0.0
        else:
            if zone_ss:  # should STOP (stop-controlled zone)
                thr = speed_threshold_stop
                run_stop_sign = float(ego_vel > thr)  # should stop but moving
            else:        # should GO (go-permitted zone)
                thr = max(float(speed_threshold_go), 1e-6)
                if front_clear:
                    speed_ratio = ego_vel / thr
                    go_stop_penalty = go_stop_weight * max(0.0, 1.0 - speed_ratio)
                    go_pass_bonus = go_pass_bonus_weight * min(max(speed_ratio - 1.0, 0.0), 1.0)
                    run_stop_sign = go_stop_penalty - go_pass_bonus
                else:
                    run_stop_sign = 0.0
        

        # collision
        collision = int(ego_status['collide'])

        total_reward = self.reward_model.get_reward(
            off_road=off_road,
            emergency_lane=emergency_lane,
            off_global_route=off_global_route,
            run_red_light=run_red_light, 
            run_stop_sign=run_stop_sign, 
            collision=collision
        )
        
        return total_reward
