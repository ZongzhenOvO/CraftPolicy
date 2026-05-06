import torch

from typing import Dict
from rift.ego.forward_simulation.traj_eval.collision_check import get_collision_matrix
from rift.ego.forward_simulation.traj_eval.off_road_check import get_off_road_matrix
from rift.ego.forward_simulation.traj_eval.ref_line_check import get_ref_line_info
from rift.gym_carla.reward.reward_model import REWARD_MODELS


class GigaFlowReturnModel:
    def __init__(self, sim_cfg):
        # Initialize the GigaFlow reward model
        self.reward_model = REWARD_MODELS[sim_cfg.reward_model]()

    def to(self, device):
        target = torch.device(device)
        self.reward_model.to(target)
        return self

    def compute_batch_return(self, batch_data, batch_mask, batch_rollout):
        reward_inputs = self.build_reward_inputs(
            batch_data, batch_mask, batch_rollout
        )

        batch_rollout_return = self.get_rollout_return(
            **reward_inputs
        )  # [B, G]

        return batch_rollout_return

    def build_reward_inputs(self, batch_data, batch_mask, batch_rollout):
        """

        Parameters
        ----------
        batch_data : Dict
            The batch data containing ego status, global route, map polygons, etc.
        batch_mask : Dict
            The batch mask indicating valid trajectories.
        batch_rollout : torch.Tensor
            The batch of rollouts. Shape [B, G, T, 2].
        Returns
        -------
        
        """
        reward_inputs = {
            'data_rollout': batch_rollout
        }

        # get delta_angle, delta_dis in local coord
        reward_inputs['delta_dis'], reward_inputs['delta_angle'] = get_ref_line_info(batch_data, batch_mask, batch_rollout)  # [B, G, T]
        # check collision between center rollout traj and other vehicles rollout traj
        reward_inputs['collision_matrix'] = get_collision_matrix(batch_rollout, batch_mask)  # [B, G, T]
        # check off road
        reward_inputs['off_road_matrix'] = get_off_road_matrix(batch_data, batch_rollout)  # [B, G, T]

        return reward_inputs


    def get_rollout_return(self,
        delta_dis: torch.Tensor,           # [B, G, T]
        delta_angle: torch.Tensor,         # [B, G, T]
        data_rollout: Dict,
        collision_matrix: torch.Tensor,    # [B, G, T]
        off_road_matrix: torch.Tensor,     # [B, G, T]
        gamma=0.98
    ):
        """
        Fully vectorised replacement for the nested-loop implementation.
        Operates entirely on tensors (CPU or CUDA) with no Python loops.
        Parameters
        ----------
        delta_dis : torch.Tensor
            Signed lateral distance (+ left, - right) w.r.t. the ref-line tangent.
            Shape [B, G, T].
        delta_angle : torch.Tensor
            Heading error (candidate - ref-line) wrapped into (–π, π].
            Shape [B, G, T].
        data_rollout : Dict
            Batch rollout data containing speed, acceleration, angular velocity, and angular acceleration.
        collision_matrix : torch.Tensor
            Collision matrix indicating whether the center vehicle collides with any other vehicle
            at any time-step t in the rollout. Shape [B, G, T].
        off_road_matrix : torch.Tensor
            Off-road matrix indicating whether the center vehicle is off-road at any time-step t in the rollout.
            Shape [B, G, T].
        gamma : float
            Discount factor for the rewards. Default is 0.98.
        Returns
        -------
        rewards : torch.Tensor
            The computed rewards for each trajectory in the rollout.
            Shape [B, G]. Each element is the sum of discounted rewards for a trajectory.
        """

        device = delta_dis.device
        B, G, T = delta_dis.shape

        rollout_speed = data_rollout["speed"]                       # [B, G, T]
        rollout_acc = data_rollout["acceleration"]                  # [B, G, T]
        rollout_angular_vel = data_rollout["angular_velocity"]      # [B, G, T]
        rollout_angular_acc = data_rollout["angular_acceleration"]  # [B, G, T]

        # 1) dense reward for every [b, g, t]
        rewards = self.reward_model.get_reward_tensor(
            delta_dis, delta_angle,
            rollout_speed, rollout_acc,
            rollout_angular_vel, rollout_angular_acc,
            collision_matrix.float(), off_road_matrix.float(),
        )  # (B, G, T)

        # 2) apply discount factors γ^t
        gamma_pow = torch.pow(
            torch.as_tensor(gamma, dtype=rewards.dtype, device=device),
            torch.arange(T, dtype=rewards.dtype, device=device)
        ).view(1, 1, T)                 # (1, 1, T)
        rewards = rewards * gamma_pow   # (B, G, T)

        # 3) zero-out steps *after* the first collision, keep the collision step itself
        # cumsum the collision matrix along time axis
        cumsum_coll = torch.cumsum(collision_matrix.int(), dim=2)   # [B, G, T]
        # first collision step
        coll_first = collision_matrix & (cumsum_coll == 1)
        # no collision before the first collision, i.e. cumsum == 0
        alive_before = (cumsum_coll == 0)                  # True until (but excl.) collision
        # keep the collision step itself
        alive_mask   = alive_before | coll_first

        rewards = rewards * alive_mask                     # [B, G, T]

        # 4) return for each trajectory
        return rewards.sum(dim=2)                          # [B, G]