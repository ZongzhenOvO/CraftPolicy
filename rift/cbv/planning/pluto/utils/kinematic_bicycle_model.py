"""
Kinematic bicycle model describing the motion of a car given its state and action.
"""

import numpy as np


class KinematicBicycleModel():
    """
    Kinematic bicycle model describing the motion of a car given its state and action.
    """

    def __init__(self, time_step):
        """
        Kinematic bicycle model describing the motion of a car given its state and action.
        Tuned parameters are taken from World on Rails.

        Args:
            config (GlobalConfig): Object of the config for hyperparameters.
        """

        self.time_step = time_step
        self.front_wheel_base = -0.090769015
        self.rear_wheel_base = 1.4178275
        self.steering_gain = 0.36848336
        self.brake_acceleration = -4.952399
        self.throttle_acceleration = 0.5633837
        self.throttle_values = np.array([
            9.63873001e-01, 4.37535692e-04, -3.80192912e-01, 1.74950069e+00, 9.16787414e-02, -7.05461530e-02,
            -1.05996152e-03, 6.71079346e-04
        ])
        self.brake_values = np.array([
            9.31711370e-03, 8.20967431e-02, -2.83832427e-03, 5.06587474e-05, -4.90357228e-07, 2.44419284e-09,
            -4.91381935e-12
        ])
        self.throttle_threshold_during_forecasting = 0.3

    def forecast_other_vehicles(self, locations, headings, speeds, actions):
        """
        Forecast the future states of other vehicles based on their current states and actions.

        Args:
            locations (numpy.ndarray): Array of (x, y, z) coordinates representing the locations of other vehicles.
            headings (numpy.ndarray): Array of heading angles (in radians) for other vehicles.
            speeds (numpy.ndarray): Array of speeds (in m/s) for other vehicles.
            actions (numpy.ndarray): Array of actions (throttle, steer brake) for other vehicles.

        Returns:
            tuple: A tuple containing the forecasted locations, headings, and speeds for other vehicles.
        """
        throttles, steers, brakes = actions[:, 0], actions[:, 1], np.nan_to_num(actions[:, 2], nan=0.0).astype(np.uint8)
        wheel_angles = self.steering_gain * steers
        slip_angles = np.arctan(self.rear_wheel_base / (self.front_wheel_base + self.rear_wheel_base) *
                                np.tan(wheel_angles))

        next_x = locations[:, 0] + speeds * np.cos(headings + slip_angles) * self.time_step
        next_y = locations[:, 1] + speeds * np.sin(headings + slip_angles) * self.time_step
        next_headings = headings + speeds / self.rear_wheel_base * np.sin(slip_angles) * self.time_step

        next_speeds = speeds + self.time_step * np.where(brakes, self.brake_acceleration,
                                                         throttles * self.throttle_acceleration)
        next_speeds = np.maximum(0.0, next_speeds)

        next_locations = np.column_stack([next_x, next_y, locations[:, 2]])

        return next_locations, next_headings, next_speeds

    def forecast_ego_vehicle(self, location, heading, speed, action):
        """
        Forecast the future state of the ego vehicle based on its current state and action.

        Args:
            location (numpy.ndarray): Array of (x, y, z) coordinates representing the location of the ego vehicle.
            heading (numpy.ndarray): Current heading angle (in radians) of the ego vehicle.
            speed (numpy.ndarray): Current speed (in m/s) of the ego vehicle.
            action (numpy.ndarray): Action (throttle, steer, brake) for the ego vehicle.

        Returns:
            tuple: A tuple containing the forecasted location, heading, and speed for the ego vehicle.
        """

        throttle, steer, brake = action.T

        wheel_angle = self.steering_gain * steer
        slip_angle  = np.arctan(
            self.rear_wheel_base /
            (self.front_wheel_base + self.rear_wheel_base) *
            np.tan(wheel_angle)
        )

        dt = self.time_step
        next_x = location[:, 0] + speed * np.cos(heading + slip_angle) * dt
        next_y = location[:, 1] + speed * np.sin(heading + slip_angle) * dt
        next_heading = heading + speed / self.rear_wheel_base * np.sin(slip_angle) * dt

        next_speed = np.empty_like(speed)
        brake_mask = brake > 0.0

        if brake_mask.any():
            sp_kph = (speed[brake_mask] * 3.6)[:, None]
            feats  = sp_kph ** np.arange(1, 8)
            next_speed[brake_mask] = (feats @ self.brake_values) / 3.6

        acc_mask = ~brake_mask
        if acc_mask.any():
            th  = np.clip(throttle[acc_mask], 0.0, 1.0)
            low = th < self.throttle_threshold_during_forecasting

            keep_idx  = np.where(acc_mask)[0][low]
            next_speed[keep_idx] = speed[keep_idx]

            accel_idx = np.where(acc_mask)[0][~low]
            if accel_idx.size:
                sp   = speed[accel_idx] * 3.6
                thv  = throttle[accel_idx]
                feats = np.column_stack([
                    sp, sp**2, thv, thv**2,
                    sp * thv, sp * thv**2,
                    sp**2 * thv, sp**2 * thv**2
                ])
                next_speed[accel_idx] = (feats @ self.throttle_values) / 3.6

        next_speed = np.maximum(0.0, next_speed)
        next_location = np.column_stack((next_x, next_y))

        return next_location, next_heading, next_speed
