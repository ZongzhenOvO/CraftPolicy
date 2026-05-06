#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : history_feature_builder.py
@Date    : 2025/05/30
'''

import torch
from typing import Deque, List
from collections import deque
from nuplan_plugin.actor_state.tracked_objects_types import TrackedObjectType
from rift.cbv.planning.pluto.feature_builder.common import rotate_round_z_axis_torch
from rift.util.nuplan_state_utils import CarlaAgentState
from rift.gym_carla.utils.common import normalize_angle_torch

# Define constants for index positions in the feature vector
CIDX = {
    "rear_x": 0, "rear_y": 1,    # global
    "rear_h": 2,                 # global
    "rear_vx": 3, "rear_vy": 4,  # local
    "rear_ax": 5, "rear_ay": 6,  # local
    "rear_global_vx": 7, "rear_global_vy": 8,   # global
    "rear_global_ax": 9, "rear_global_ay": 10,  # global
    "rear_speed": 11,
    "rear_angular_vel": 12,
    "width": 13, "length": 14,
    "category": 15,
    "valid_mask": 16,
}
# others state all under global coordinate
OIDX = {
    "center_x": 0, "center_y": 1,    # global
    "center_h": 2,                   # global
    "center_vx": 3, "center_vy": 4,  # global
    "center_speed": 5,
    "width": 6, "length": 7,
    "category": 8,
    "valid_mask": 9,
}

class HistoryFeatureBuilder():
    def __init__(self, history_samples: int, virtual_time_step: float = 0.1):
        self.history_samples = history_samples + 1
        self.virtual_time_step = virtual_time_step
        interested_objects_types = [
            TrackedObjectType.EGO,
            TrackedObjectType.VEHICLE,
            TrackedObjectType.PEDESTRIAN,
            TrackedObjectType.BICYCLE,
        ]
        self.object_type_to_index = {obj_type: idx for idx, obj_type in enumerate(interested_objects_types)}

    def transfer_center_states_to_features(self, center_history_states: List[CarlaAgentState], dtype, device):
        """
        Transfer the center history states to a format suitable for the tracker.
        Parameters
        ----------
        center_history_states: List[CarlaAgentState]  [Th]
            The history states of the center agent (ego vehicle).

        dtype: torch.dtype
            The data type for the output tensor.
        device: torch.device
            The device to place the output tensor on.
        Returns
        -------
        torch.Tensor [Th, C1]
            The transferred center history features.
        """
        center_history_features: deque[torch.Tensor] = deque(maxlen=self.history_samples)

        cur = center_history_states[-1]
        shape = torch.tensor([cur.car_footprint.width,
                            cur.car_footprint.length],
                            device=device, dtype=dtype)         # (2,)
        category = torch.tensor([self.object_type_to_index[TrackedObjectType.EGO]],
                                device=device, dtype=dtype)     # (1,)
        
        valid_mask = torch.ones((1,), dtype=torch.bool, device=device)

        # Push real history first
        for st in center_history_states:
            # rear-axle position
            rear_pos_tensor = torch.tensor(st.rear_axle.array, device=device, dtype=dtype)
            # rear-axle heading
            rear_heading_tensor = torch.tensor([st.rear_axle.heading], device=device, dtype=dtype)  # (1,)
            # rear speed
            rear_speed_tensor = torch.tensor([st.dynamic_car_state.speed], device=device, dtype=dtype)    # (1,)
            rear_vel_tensor = torch.tensor(st.dynamic_car_state.rear_axle_velocity_2d.array, device=device, dtype=dtype) # (2,)
            rear_acc_tensor = torch.tensor(st.dynamic_car_state.rear_axle_acceleration_2d.array, device=device, dtype=dtype)
            # Convert rear axle velocity and acceleration to global frame
            rear_global_vel = rotate_round_z_axis_torch(rear_vel_tensor.unsqueeze(0), -rear_heading_tensor).squeeze(0)  # (2, )
            rear_global_acc = rotate_round_z_axis_torch(rear_acc_tensor.unsqueeze(0), -rear_heading_tensor).squeeze(0)  # (2, )
            # angular velocity
            rear_angular_vel = torch.tensor([st.dynamic_car_state.angular_velocity], device=device, dtype=dtype)  # (1, )
            # Concatenate features
            combo = torch.cat((
                rear_pos_tensor,              # (2, )
                rear_heading_tensor,          # (1, )
                rear_vel_tensor,              # (2, )
                rear_acc_tensor,              # (2, )
                rear_global_vel,              # (2, )
                rear_global_acc,              # (2, )
                rear_speed_tensor,            # (1, )
                rear_angular_vel,             # (1, )
                shape,                        # (2, )
                category,                     # (1, )
                valid_mask                    # (1, )
            ), dim=0)  # (C1, )

            center_history_features.append(combo)
        
        center_history_features = torch.stack(list(center_history_features), dim=0)  # (Th, C1)

        return center_history_features


    def transfer_others_states_to_features(self, others_history_states: List[List[CarlaAgentState]], dtype, device):
        """
        Transfer the others' history states to a format suitable for the tracker.

        Parameters
        ----------
        others_history_states: List[List[CarlaAgentState]]  [N][Th]
            The history states of other agents.

        Returns
        -------
        torch.Tensor [Th, N, C2]
            The transferred others history features.
        """
        N = len(others_history_states)
    
        # If there are no other agents or all histories are empty, return an empty tensor
        if N == 0 or all(len(hist) == 0 for hist in others_history_states):
            return torch.zeros(self.history_samples, 0, 10, dtype=dtype, device=device)
        
        others_history_features: deque[torch.Tensor] = deque(maxlen=self.history_samples)
        Th = len(others_history_states[0])  # Number of history samples

        category = torch.tensor([
            self.object_type_to_index[hist[-1].agent_state.tracked_object_type]
            for hist in others_history_states
        ], dtype=dtype, device=device).unsqueeze(1)  # (N, 1)

        shapes = torch.tensor([
            [hist[-1].agent_state.box.width, hist[-1].agent_state.box.length]
            for hist in others_history_states
        ], dtype=dtype, device=device)  # (N, 2)

        valid_mask = torch.ones((N, 1), dtype=torch.bool, device=device)

        for t in range(Th):
            positions = torch.tensor([s[t].agent_state.center.array for s in others_history_states], dtype=dtype, device=device)  # (N, 2)
            headings = torch.tensor([s[t].agent_state.center.heading for s in others_history_states], dtype=dtype, device=device)  # (N,)
            velocities = torch.tensor([s[t].agent_state.velocity.array for s in others_history_states], dtype=dtype, device=device)  # (N, 2)
            speed = torch.tensor([s[t].agent_state.velocity.magnitude() for s in others_history_states], dtype=dtype, device=device)  # (N,)

            feat_t = torch.cat([
                positions,              # (N, 2) 
                headings.unsqueeze(1),  # (N, 1)
                velocities,             # (N, 2)
                speed.unsqueeze(1),     # (N, 1)
                shapes,                 # (N, 2)
                category,               # (N, 1)
                valid_mask              # (N, 1)                
            ], dim=1)  # (N, C2)  all under global coordinate

            others_history_features.append(feat_t)

        others_history_features = torch.stack(list(others_history_features), dim=0) # (Th, N, C2)

        return others_history_features

    def update_center_history_features(self,
        rear_pos: torch.Tensor,                       # [BG, 2]
        rear_heading:  torch.Tensor,                  # [BG, 1]
        rear_speed:  torch.Tensor,                    # [BG, 1]
        center_history_features: Deque[torch.Tensor], # [T][BG, C1]
    ) -> Deque[torch.Tensor]: 
        """
        Update the last frame in the deque with the new virtual state.
        Args:
            rear_pos: [BG, 2] the new rear position
            rear_heading: [BG, 1] the new rear heading
            rear_speed: [BG, 1] the new rear speed
            center_history_features: Deque[torch.Tensor], the deque of history features
        Returns:
            center_history_features: Deque[torch.Tensor], updated deque with new virtual state
        """
        # ------------------------------------------------------------------
        prev_feature = center_history_features[-1]                               # [BG, C1]
        prev_vel = prev_feature[:, CIDX["rear_vx"]:CIDX["rear_vy"]+1]            # [BG, 2]
        prev_heading = prev_feature[:, CIDX["rear_h"]:CIDX["rear_h"]+1]          # [BG, 1]
        shape = prev_feature[:, CIDX["width"]:CIDX["length"] + 1]                # [BG, 2]
        category = prev_feature[:, CIDX["category"]:CIDX["category"] + 1]        # [BG, 1]
        valid_mask = prev_feature[:, CIDX["valid_mask"]:CIDX["valid_mask"] + 1]  # [BG, 1]

        dir_vec = torch.cat((torch.cos(rear_heading), torch.sin(rear_heading)), dim=1)  # [BG, 2]
        rear_vel = rear_speed * dir_vec  # [BG, 2]

        # Rear-axle acceleration (forward diff)
        rear_acc = (rear_vel - prev_vel) / self.virtual_time_step  # [BG, 2]

        # Rear-axle angular velocity
        rear_angular_vel = normalize_angle_torch(rear_heading - prev_heading) / self.virtual_time_step  # [BG, 1]

        # Convert to global frame
        rear_global_vel = rotate_round_z_axis_torch(rear_vel, -rear_heading.squeeze(-1))  # [BG, 2]
        rear_global_acc = rotate_round_z_axis_torch(rear_acc, -rear_heading.squeeze(-1))  # [BG, 2]

        # Concatenate and store
        combo = torch.cat((
            rear_pos,                         # rear pos [BG, 2]
            rear_heading,                     # rear heading [BG, 1]
            rear_vel,                         # rear velocity [BG, 2]
            rear_acc,                         # rear acceleration [BG, 2]
            rear_global_vel,                  # rear global velocity [BG, 2]
            rear_global_acc,                  # rear global acceleration [BG, 2]
            rear_speed,                       # rear speed [BG, 1]
            rear_angular_vel,                 # rear angular velocity [BG, 1]
            shape,                            # shape [BG, 2]
            category,                         # category [BG, 1]
            valid_mask                        # valid mask [BG, 1]
        ), dim=1)  # [BG, C1]

        center_history_features.append(combo)

        return center_history_features  # [T+1][BG, C1]

    def update_others_history_features(self,
        others_history_features: Deque[torch.Tensor],  # [Th][BG, N, C2]
        virtual_state: torch.Tensor                    # [BG, N, 5]: [x,y,heading,spd_x,spd_y]
    ) -> Deque[torch.Tensor]:
        """
        Given the existing deque of [BG, N, C2] history features and a new
        virtual_state [BG, N,5], build the next [N,10] frame by re-using
        shape/valid/category from the last frame and appending it.
        """
        last_feature = others_history_features[-1]     # [BG, N, C2]
        virtual_velocity = virtual_state[:, :, 3:5]    # [BG, N, 2]
        virtual_speed = torch.norm(virtual_velocity, dim=2, keepdim=True)  # [BG, N, 1]
        
        # last_feature[:, OIDX["width"]:OIDX["valid_mask"]+1] is (width,length,category,valid_mask) → [BG, N, 4]
        others_history_features.append(
            torch.cat([virtual_state, virtual_speed, last_feature[:, :, OIDX["width"]:OIDX["valid_mask"] + 1]], dim=2)  # → [BG, N, C2]
        )  # [T+1, BG, N, C2]
        return others_history_features