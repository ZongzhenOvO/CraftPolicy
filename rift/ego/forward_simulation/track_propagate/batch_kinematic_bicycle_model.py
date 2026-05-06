import torch

from typing import Tuple


class BatchKinematicBicycleModel:
    """
    Unified batch version of the kinematic bicycle model, handling both ego and surrounding vehicles.
    """

    def __init__(self, time_step=0.1):
        """
        Args:
            config: An object containing model parameters:
                - time_step
                - front_wheel_base
                - rear_wheel_base
                - steering_gain
                - brake_values (shape: [7,])
                - throttle_values (shape: [8,])
                - throttle_threshold_during_forecasting
        """
        #  Time step for the model
        self.time_step = torch.tensor(time_step, dtype=torch.float32)

        # Kinematic bicycle model parameters tuned from World on Rails.
        # vehicle geometry (tuned from World on Rails)
        self.Lf = torch.tensor(-0.090769015, dtype=torch.float32)
        self.Lr = torch.tensor(1.4178275,    dtype=torch.float32)
        self.steering_gain = torch.tensor(0.36848336, dtype=torch.float32)

        # brake / throttle polynomial coefficients
        self.brake_values = torch.tensor(
            [9.31711370e-03, 8.20967431e-02, -2.83832427e-03, 5.06587474e-05,
             -4.90357228e-07, 2.44419284e-09, -4.91381935e-12],
            dtype=torch.float32
        )
        self.throttle_values = torch.tensor(
            [9.63873001e-01, 4.37535692e-04, -3.80192912e-01, 1.74950069e+00,
             9.16787414e-02, -7.05461530e-02, -1.05996152e-03, 6.71079346e-04],
            dtype=torch.float32
        )

        self.throttle_threshold = torch.tensor(0.3, dtype=torch.float32)

        # Kinematic bicycle model parameters tuned from World on Rails.
        # Distance from the rear axle to the front axle of the vehicle.
        self.front_wheel_base = torch.tensor(-0.090769015, dtype=torch.float32)
        # Distance from the rear axle to the center of the rear wheels.
        self.rear_wheel_base = torch.tensor(1.4178275, dtype=torch.float32)
        # Deceleration rate when braking (m/s^2) of other vehicles.
        self.brake_acceleration = torch.tensor(-4.952399, dtype=torch.float32)
        # Acceleration rate when throttling (m/s^2) of other vehicles.
        self.throttle_acceleration = torch.tensor(0.5633837, dtype=torch.float32)

    def to(self, device):
        target = torch.device(device)
        tensor_attrs = [
            'time_step', 'Lf', 'Lr', 'steering_gain', 'brake_values', 'throttle_values',
            'throttle_threshold', 'front_wheel_base', 'rear_wheel_base',
            'brake_acceleration', 'throttle_acceleration'
        ]
        for name in tensor_attrs:
            value = getattr(self, name, None)
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.to(target))
        return self

    @torch.inference_mode()
    def forward(self,
                 locations: torch.Tensor,   # (G, 2)
                 headings:  torch.Tensor,   # (G,)
                 speeds:    torch.Tensor,   # (G,)   m/s
                 actions:   torch.Tensor    # (G, 3) throttle, steer, brake
                 ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict next state for each vehicle in the batch.

        Returns
        -------
        next_locations : torch.Tensor (G, 2)
        next_headings  : torch.Tensor (G,)
        next_speeds    : torch.Tensor (G,)  non-negative, m/s
        """
        # ensure tensors are on the correct device / dtype
        locations = locations.to(dtype=torch.float32)
        headings  = headings.to(dtype=torch.float32)
        speeds    = speeds.to(dtype=torch.float32)
        actions   = actions.to(dtype=torch.float32)

        throttle, steer, brake = actions.unbind(dim=1)
        brake_bool = brake.round().bool()        # treat >0.5 as braking

        # bicycle kinematics
        wheel_angle = self.steering_gain * steer
        slip_angle  = torch.atan((self.Lr / (self.Lf + self.Lr)) *
                                 torch.tan(wheel_angle))

        dx = speeds * torch.cos(headings + slip_angle) * self.time_step
        dy = speeds * torch.sin(headings + slip_angle) * self.time_step
        next_headings = headings + (speeds / self.Lr) * torch.sin(slip_angle) * self.time_step

        next_locations = locations.clone()
        next_locations[:, 0] += dx
        next_locations[:, 1] += dy

        # speed update in kph for polynomial convenience
        speed_kph = speeds * 3.6

        # brake polynomial: v¹ … v⁷
        v_powers = torch.stack([speed_kph.pow(i) for i in range(1, 8)], dim=1)
        next_speed_kph_brake = v_powers @ self.brake_values

        # throttle polynomial features
        v  = speed_kph
        v2 = v * v
        t  = throttle
        t2 = t * t
        throttle_feats = torch.stack(
            [v, v2, t, t2, v * t, v * t2, v2 * t, v2 * t2],
            dim=1
        )
        next_speed_kph_throttle = throttle_feats @ self.throttle_values

        # choose which update applies
        throttle_mask = (~brake_bool) & (throttle >= self.throttle_threshold)

        next_speed_kph = torch.where(brake_bool, next_speed_kph_brake, speed_kph)
        next_speed_kph = torch.where(throttle_mask, next_speed_kph_throttle,
                                     next_speed_kph)

        # convert back to m/s and clamp to non-negative
        next_speeds = torch.clamp(next_speed_kph / 3.6, min=0.0)

        return next_locations, next_headings, next_speeds
    
    @torch.inference_mode()
    def forecast_other_vehicles(self, locations: torch.Tensor, headings: torch.Tensor, speeds: torch.Tensor, actions: torch.Tensor):
        """
        Forecast the future states of other vehicles based on their current states and actions.
        
        Args:
            locations (torch.Tensor): Tensor of shape (N, 2) representing the (x, y) coordinates of other vehicles.
            headings (torch.Tensor): Tensor of shape (N,) representing the heading angles (in radians) for other vehicles.
            speeds (torch.Tensor): Tensor of shape (N,) representing the speeds (in m/s) for other vehicles.
            actions (torch.Tensor): Tensor of shape (N, 3) representing the actions (throttle, steer, brake) for other vehicles.
        
        Returns:
            tuple: A tuple containing the forecasted locations, headings, and speeds for other vehicles.
        """
        throttles = torch.clamp(actions[:, 0], 0.0, 1.0)
        steers = actions[:, 1]
        brakes = torch.clamp(actions[:, 2], 0.0, 1.0)
        
        # Apply steering gain and calculate slip angle
        wheel_angles = self.steering_gain * steers
        slip_angles = torch.atan(self.rear_wheel_base / (self.front_wheel_base + self.rear_wheel_base) *
                                torch.tan(wheel_angles))

        # Forecast next positions
        next_x = locations[:, 0] + speeds * torch.cos(headings + slip_angles) * self.time_step
        next_y = locations[:, 1] + speeds * torch.sin(headings + slip_angles) * self.time_step
        next_headings = headings + speeds / self.rear_wheel_base * torch.sin(slip_angles) * self.time_step

        # Forecast next speeds with continuous brake intensity:
        # brake in [0, 1] blends from throttle acceleration to full brake deceleration.
        net_acc = (1.0 - brakes) * (throttles * self.throttle_acceleration) + brakes * self.brake_acceleration
        next_speeds = speeds + self.time_step * net_acc
        next_speeds = torch.maximum(torch.tensor(0.0, device=locations.device), next_speeds)

        # Combine forecasted positions
        next_locations = torch.stack([next_x, next_y], dim=1)

        return next_locations, next_headings, next_speeds
