#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : pluto_feature.py
@Date    : 2024/10/18
'''

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from rift.cbv.planning.pluto.utils.utils import to_device, to_numpy, to_tensor


@dataclass
class PlutoFeature():
    data: Dict[str, Any]  # anchor sample
    data_p: Dict[str, Any] = None  # positive sample
    data_n: Dict[str, Any] = None  # negative sample
    data_n_info: Dict[str, Any] = None  # negative sample info

    @classmethod
    def collate(cls, feature_list: List['PlutoFeature']) -> 'PlutoFeature':
        batch_data = {}

        pad_keys = ["agent", "map"]
        stack_keys = ["current_state"]

        if "reference_line" in feature_list[0].data:
            pad_keys.append("reference_line")
        if "static_objects" in feature_list[0].data:
            pad_keys.append("static_objects")
        if "cost_maps" in feature_list[0].data:
            stack_keys.append("cost_maps")

        if feature_list[0].data_n is not None:
            for key in pad_keys:
                batch_data[key] = {
                    k: pad_sequence(
                        [f.data[key][k] for f in feature_list]
                        + [f.data_p[key][k] for f in feature_list]
                        + [f.data_n[key][k] for f in feature_list],
                        batch_first=True,
                    )
                    for k in feature_list[0].data[key].keys()
                }

            batch_data["data_n_valid_mask"] = torch.Tensor(
                [f.data_n_info["valid_mask"] for f in feature_list]
            ).bool()
            batch_data["data_n_type"] = torch.Tensor(
                [f.data_n_info["type"] for f in feature_list]
            ).long()

            for key in stack_keys:
                batch_data[key] = torch.stack(
                    [f.data[key] for f in feature_list]
                    + [f.data_p[key] for f in feature_list]
                    + [f.data_n[key] for f in feature_list],
                    dim=0,
                )
        elif feature_list[0].data_p is not None:
            for key in pad_keys:
                batch_data[key] = {
                    k: pad_sequence(
                        [f.data[key][k] for f in feature_list]
                        + [f.data_p[key][k] for f in feature_list],
                        batch_first=True,
                    )
                    for k in feature_list[0].data[key].keys()
                }

            for key in stack_keys:
                batch_data[key] = torch.stack(
                    [f.data[key] for f in feature_list]
                    + [f.data_p[key] for f in feature_list],
                    dim=0,
                )
        else:
            for key in pad_keys:
                batch_data[key] = {
                    k: pad_sequence(
                        [f.data[key][k] for f in feature_list], batch_first=True
                    )
                    for k in feature_list[0].data[key].keys()
                }

            for key in stack_keys:
                batch_data[key] = torch.stack(
                    [f.data[key] for f in feature_list], dim=0
                )

        return PlutoFeature(data=batch_data)

    def to_feature_tensor(self) -> 'PlutoFeature':
        new_data = {}
        for k, v in self.data.items():
            new_data[k] = to_tensor(v)

        if self.data_p is not None:
            new_data_p = {}
            for k, v in self.data_p.items():
                new_data_p[k] = to_tensor(v)
        else:
            new_data_p = None

        if self.data_n is not None:
            new_data_n = {}
            new_data_n_info = {}
            for k, v in self.data_n.items():
                new_data_n[k] = to_tensor(v)
            for k, v in self.data_n_info.items():
                new_data_n_info[k] = to_tensor(v)
        else:
            new_data_n = None
            new_data_n_info = None

        return PlutoFeature(
            data=new_data,
            data_p=new_data_p,
            data_n=new_data_n,
            data_n_info=new_data_n_info,
        )

    def to_numpy(self) -> 'PlutoFeature':
        new_data = {}
        for k, v in self.data.items():
            new_data[k] = to_numpy(v)
        if self.data_p is not None:
            new_data_p = {}
            for k, v in self.data_p.items():
                new_data_p[k] = to_numpy(v)
        else:
            new_data_p = None
        if self.data_n is not None:
            new_data_n = {}
            for k, v in self.data_n.items():
                new_data_n[k] = to_numpy(v)
        else:
            new_data_n = None
        return PlutoFeature(data=new_data, data_p=new_data_p, data_n=new_data_n)

    def to_device(self, device: torch.device) -> 'PlutoFeature':
        new_data = {}
        for k, v in self.data.items():
            new_data[k] = to_device(v, device)
        return PlutoFeature(data=new_data)

    def serialize(self) -> Dict[str, Any]:
        return {"data": self.data}

    @classmethod
    def deserialize(cls, data: Dict[str, Any]) -> 'PlutoFeature':
        return PlutoFeature(data=data["data"])

    @property
    def is_valid(self) -> bool:
        if "reference_line" in self.data:
            return self.data["reference_line"]["valid_mask"].any()
        else:
            return self.data["map"]["point_position"].shape[0] > 0

    @classmethod
    def normalize(
        self, data, virtual_time=False, radius=None, hist_steps=21
    ) -> 'PlutoFeature':
        cur_state = data["current_state"]
        center_xy, center_angle = cur_state[:2].copy(), cur_state[2].copy()

        rotate_mat = np.array(
            [
                [np.cos(center_angle), -np.sin(center_angle)],
                [np.sin(center_angle), np.cos(center_angle)],
            ],
            dtype=np.float64,
        )

        data["current_state"][:3] = 0
        data["agent"]["position"] = np.matmul(
            data["agent"]["position"] - center_xy, rotate_mat
        )
        data["agent"]["velocity"] = np.matmul(data["agent"]["velocity"], rotate_mat)
        data["agent"]["heading"] -= center_angle

        data["map"]["point_position"] = np.matmul(
            data["map"]["point_position"] - center_xy, rotate_mat
        )
        data["map"]["point_vector"] = np.matmul(data["map"]["point_vector"], rotate_mat)
        data["map"]["point_orientation"] -= center_angle

        data["map"]["polygon_center"][..., :2] = np.matmul(
            data["map"]["polygon_center"][..., :2] - center_xy, rotate_mat
        )
        data["map"]["polygon_center"][..., 2] -= center_angle
        data["map"]["polygon_position"] = np.matmul(
            data["map"]["polygon_position"] - center_xy, rotate_mat
        )
        data["map"]["polygon_orientation"] -= center_angle

        if "static_objects" in data:
            data["static_objects"]["position"] = np.matmul(
                data["static_objects"]["position"] - center_xy, rotate_mat
            )
            data["static_objects"]["heading"] -= center_angle

        if "reference_line" in data:
            data["reference_line"]["position"] = np.matmul(
                data["reference_line"]["position"] - center_xy, rotate_mat
            )
            data["reference_line"]["vector"] = np.matmul(
                data["reference_line"]["vector"], rotate_mat
            )
            data["reference_line"]["orientation"] -= center_angle

        if "target_position" in data["agent"]:
            # convert target info in global coordinate to center vehicle local coordinate
            data["agent"]["target_position"] = np.matmul(
                data["agent"]["target_position"] - center_xy, rotate_mat
            )
            data["agent"]["target_velocity"] = np.matmul(
                data["agent"]["target_velocity"], rotate_mat
            )
            data["agent"]["target_heading"] -= center_angle

            # convert target info to relative position, heading and velocity with respect to the current state
            target_position = (
                data["agent"]["target_position"][:, 1:]
                - data["agent"]["target_position"][:, 0][:, None]
            )
            target_heading = (
                data["agent"]["target_heading"][:, 1:]
                - data["agent"]["target_heading"][:, 0][:, None]
            )
            # target velocity still maintains in center vehicle local coordinate
            target_velocity = data["agent"]["target_velocity"][:, 1:]

            target_heading_2d = np.stack(
                [np.cos(target_heading), np.sin(target_heading)], axis=-1
            )
            target = np.concatenate(
                [
                    target_position,
                    target_heading_2d,
                    target_velocity
                ], axis=-1)
            data["agent"]["target"] = target  # [N, T_f, 6]

        if not virtual_time:
            point_position = data["map"]["point_position"]
            valid_mask = (np.abs(point_position[:, 0, :, :2]).max(-1) < radius)
            valid_polygon = valid_mask.any(-1)
            data["map"]["valid_mask"] = valid_mask

            idx = np.flatnonzero(valid_polygon)
            for k, v in data["map"].items():
                data["map"][k] = v[idx]

        return PlutoFeature(data=data)