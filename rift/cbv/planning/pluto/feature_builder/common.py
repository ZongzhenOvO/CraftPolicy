#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    : common.py
@Date    : 2024/10/18
'''
from __future__ import annotations

from enum import IntEnum

from numba import njit
import numpy as np
import torch
from nuplan_plugin.actor_state.tracked_objects_types import TrackedObjectType
from nuplan_plugin.actor_state.vehicle_parameters import get_pacifica_parameters

from nuplan_plugin.maps.maps_datatypes import SemanticMapLayer

EGO_PARAMS = get_pacifica_parameters()
LANE_LAYERS = [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]

HALF_WIDTH = EGO_PARAMS.half_width
FRONT_LENGTH = EGO_PARAMS.front_length
REAR_LENGTH = EGO_PARAMS.rear_length


class PolylineElements(IntEnum):
    """
    Enum for PolylineElements.
    """

    LANE = 0
    BOUNDARY = 1
    STOP_LINE = 2
    CROSSWALK = 3

    @classmethod
    def deserialize(cls, layer: str) -> PolylineElements:
        """Deserialize the type when loading from a string."""
        return PolylineElements.__members__[layer]


GlobalTypeMapping = {
    "AV": 0,
    TrackedObjectType.VEHICLE: 1,
    TrackedObjectType.PEDESTRIAN: 2,
    TrackedObjectType.BICYCLE: 3,
    PolylineElements.LANE: 4,
    PolylineElements.BOUNDARY: 5,
}


def interpolate_polyline(points: np.ndarray, t: int) -> np.ndarray:
    """copy from av2-api"""

    if points.ndim != 2:
        raise ValueError("Input array must be (N,2) or (N,3) in shape.")

    # the number of points on the curve itself
    n, _ = points.shape

    # equally spaced in arclength -- the number of points that will be uniformly interpolated
    eq_spaced_points = np.linspace(0, 1, t)

    # Compute the chordal arclength of each segment.
    # Compute differences between each x coord, to get the dx's
    # Do the same to get dy's. Then the hypotenuse length is computed as a norm.
    chordlen: np.ndarray = np.linalg.norm(np.diff(points, axis=0), axis=1)  # type: ignore
    # Normalize the arclengths to a unit total
    chordlen = chordlen / np.sum(chordlen)
    # cumulative arclength

    cumarc: np.ndarray = np.zeros(len(chordlen) + 1)
    cumarc[1:] = np.cumsum(chordlen)

    # which interval did each point fall in, in terms of eq_spaced_points? (bin index)
    tbins: np.ndarray = np.digitize(eq_spaced_points, bins=cumarc).astype(int)  # type: ignore

    # #catch any problems at the ends
    tbins[np.where((tbins <= 0) | (eq_spaced_points <= 0))] = 1  # type: ignore
    tbins[np.where((tbins >= n) | (eq_spaced_points >= 1))] = n - 1

    chordlen[tbins - 1] = np.where(
        chordlen[tbins - 1] == 0, chordlen[tbins - 1] + 1e-6, chordlen[tbins - 1]
    )

    s = np.divide((eq_spaced_points - cumarc[tbins - 1]), chordlen[tbins - 1])
    anchors = points[tbins - 1, :]
    # broadcast to scale each row of `points` by a different row of s
    offsets = (points[tbins, :] - points[tbins - 1, :]) * s.reshape(-1, 1)
    points_interp: np.ndarray = anchors + offsets

    return points_interp


@njit(cache=True, fastmath=True)
def get_ego_corners(rear_axle_xy: np.ndarray, heading: np.ndarray):
    """
    rear_axle_xy: [T, x, y]
    """
    ego_corners_offset = np.array(
        [
            [-REAR_LENGTH, -HALF_WIDTH],
            [-REAR_LENGTH, HALF_WIDTH],
            [FRONT_LENGTH, HALF_WIDTH],
            [FRONT_LENGTH, -HALF_WIDTH],
        ],
        dtype=np.float64,
    )
    ego_corners = rear_axle_xy[..., None, :] + ego_corners_offset[None, ...]
    rotate_mat = np.zeros((len(heading), 2, 2), dtype=np.float64)
    rotate_mat[:, 0, 0] = np.cos(heading)
    rotate_mat[:, 0, 1] = np.sin(heading)
    rotate_mat[:, 1, 0] = -np.sin(heading)
    rotate_mat[:, 1, 1] = np.cos(heading)

    ego_corners = ego_corners @ rotate_mat
    return ego_corners


@njit(cache=True, fastmath=True)
def rotate_round_z_axis(points: np.ndarray, angle: float):
    rotate_mat = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
    )
    return points @ rotate_mat


def rotate_round_z_axis_numpy(points: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """
    Rotate each 2D point (vx, vy) by its corresponding angle.
    :param points: Array of shape (..., 2) containing the points to be rotated.
    :param angles: Array of shape (...) containing the angles in radians for each point.
    :return: Rotated points of the same shape as input.
    """
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    x, y = points[..., 0], points[..., 1]
    rotated_x = x * cos_a + y * sin_a
    rotated_y = -x * sin_a + y * cos_a
    return np.stack((rotated_x, rotated_y), axis=-1)


def rotate_round_z_axis_torch(points: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """
    Rotate each 2D point (vx, vy) by its corresponding angle.
    """
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    x, y = points[:, 0], points[:, 1]
    rotated_x = x * cos_a + y * sin_a
    rotated_y = -x * sin_a + y * cos_a
    return torch.stack((rotated_x, rotated_y), dim=-1)


def rotate_torch(arr: torch.Tensor, center: torch.Tensor, angle:torch.Tensor, shift: bool, chunk_size: int=4096):
    """
    Rotate an array of shape (..., 2) using PyTorch.

    Parameters
    ----------
    arr : torch.Tensor
        Tensor of shape [BG, ..., 2], e.g.,
    center : torch.Tensor
        Tensor of shape [BG, 2] for shifting before rotation
    angle : torch.Tensor
        Tensor of shape [BG] for rotation angle in radians
    shift : bool
        Whether to subtract center before rotation
    chunk_size : int
        Size of chunks to process in parallel (default: 4096)

    Returns
    -------
    torch.Tensor
        Rotated tensor of shape [BG, ..., 2]
    """
    # ------------ 0. basic checking ------------

    BG = arr.shape[0]
    extra_dims = arr.ndim - 2                     # dim of "..."
    out = torch.empty_like(arr)

    # ------------ 1. chunking ------------
    for s in range(0, BG, chunk_size):
        e = min(s + chunk_size, BG)

        # ------------ 2. chunking data ------------
        arr_chunk    = arr[s:e]                   # [k, ..., 2]
        center_chunk = center[s:e]                # [k, 2]
        angle_chunk  = angle[s:e]                 # [k]

        if shift:                                # shift center before rotation
            # (k, 2) → (k, 1, …, 1, 2) broadcasting
            center_view = center_chunk.view((e - s,) + (1,) * extra_dims + (2,))
            arr_chunk   = arr_chunk - center_view

        # ------------ 3. rotation ------------
        cos_a = torch.cos(angle_chunk).view((e - s,) + (1,) * extra_dims)
        sin_a = torch.sin(angle_chunk).view((e - s,) + (1,) * extra_dims)

        x, y  = arr_chunk[..., 0], arr_chunk[..., 1]  # [x, y] shape: [k, ..., 1]

        # ------------ 4. rotation formula ------------
        x_rot =   x * cos_a + y * sin_a
        y_rot = - x * sin_a + y * cos_a

        out[s:e] = torch.stack((x_rot, y_rot), dim=-1)

    return out