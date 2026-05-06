import math
import numpy as np
import torch


class GigaFlowRewardModel:
    def __init__(self):
        """
        Dense reward model from gigaflow.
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
            'alpha_collision': 20.0,
            'alpha_boundary': 5.0,
            'alpha_comfort': 0.8,
            'alpha_l_align': 0.5,
            'alpha_vel_align': 0.05,
            'alpha_l_center': 0.8,
            'alpha_center_bias': 0.0,
            'alpha_velocity': 0.1,
            'alpha_timestep': 0.1,
        }

    def get_reward(self, delta_dis, delta_angle, speed, acc, angular_speed, angular_acc, collision, offroad):
        """
            Compute the Dense Reward.
        """

        R_collision = - (self.params['alpha_collision'] + abs(speed)) * collision
        R_offroad = - self.params['alpha_boundary'] * offroad
        R_comfort = - self.params['alpha_comfort'] * (int((acc > 2.4) or (acc < -4.05)) + int(abs(angular_acc) > 4))
        R_l_align = self.params['alpha_l_align'] * (min(np.cos(delta_angle), 0) + self.params['alpha_vel_align'] * min(np.cos(delta_angle) * speed, 0) + 0.3 * (1 - abs(delta_angle) / (np.pi / 2)))
        R_l_center = - self.params['alpha_l_center'] * int(np.cos(delta_angle) > 0.5) * (abs(delta_dis - self.params['alpha_center_bias']) - 0.2 / np.exp(abs(delta_dis - self.params['alpha_center_bias']) - 0.5))
        R_velocity = self.params['alpha_velocity'] * max(np.cos(delta_angle), 0) * int(3 < abs(speed) < 12) * abs(speed)
        R_timestep = - self.params['alpha_timestep'] * int(abs(speed) > 0 or abs(acc) > 0)
        
        total_reward = (R_collision + R_offroad + R_comfort + R_l_align + 
                        R_l_center + R_velocity + R_timestep)
                        
        return total_reward
    
    def get_reward_tensor(
        self,
        delta_dis:        torch.Tensor,   # any shape
        delta_angle:      torch.Tensor,   # any shape (same as above)
        speed:            torch.Tensor,
        acc:              torch.Tensor,
        angular_speed:    torch.Tensor,   # kept for API symmetry
        angular_acc:      torch.Tensor,
        collision:        torch.Tensor,   # 0 / 1
        offroad:          torch.Tensor,   # 0 / 1
    ) -> torch.Tensor:
        """
        Vectorised replacement for the original scalar get_reward().
        All inputs must share device & dtype; shapes must be broadcast-compatible.
        """

        # -------------- pre-compute reused terms ---------------------- #
        abs_speed      = speed.abs()
        abs_acc        = acc.abs()
        abs_ang_acc    = angular_acc.abs()
        cos_da         = torch.cos(delta_angle)
        abs_da         = delta_angle.abs()
        abs_center_dev = (delta_dis - self.params_tensor['alpha_center_bias']).abs()

        # -------------- reward components (1-to-1 with original) ------ #
        R_collision = -(self.params_tensor['alpha_collision'] + abs_speed) * collision

        R_offroad = -self.params_tensor['alpha_boundary'] * offroad

        R_comfort = -self.params_tensor['alpha_comfort'] * (
            ((acc > 2.4) | (acc < -4.05)).float() + (abs_ang_acc > 4).float()
        )

        R_l_align = self.params_tensor['alpha_l_align'] * (
            torch.minimum(cos_da, torch.zeros_like(cos_da)) +
            self.params_tensor['alpha_vel_align'] *
            torch.minimum(cos_da * speed,
                          torch.zeros_like(cos_da)) +
            0.3 * (1 - abs_da / (math.pi / 2))
        )

        R_l_center = -self.params_tensor['alpha_l_center'] * (cos_da > 0.5).float() * (
            abs_center_dev -
            0.2 / torch.exp(abs_center_dev - 0.5)
        )

        R_velocity = self.params_tensor['alpha_velocity'] * \
            torch.maximum(cos_da, torch.zeros_like(cos_da)) * \
            ((abs_speed > 3) & (abs_speed < 12)).float() * abs_speed

        R_timestep = -self.params_tensor['alpha_timestep'] * (
            (abs_speed > 0) | (abs_acc > 0)
        ).float()

        # ---------------- total reward -------------------------------- #
        return (R_collision + R_offroad + R_comfort + R_l_align +
                R_l_center + R_velocity + R_timestep)
    
    def get_params(self):
        """
        Return the current hyperparameters of the reward model.
        """
        return self.params
    
