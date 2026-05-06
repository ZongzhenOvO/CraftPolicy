#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
Shared helpers and constants for critical metric calculations.
"""
import numpy as np

# Constants grouped with helpers to minimize auxiliary files
K_TTC = 1.0      # Used for TTC determination condition
PI = 3.14159
GAMMA = 0.01396
D_SAFE = 0
KW = 1.2         # Used for EI parallel determination condition
ROUND_DIGITS = 2


def get_vehicle_bbox(x, y, l, w, h, cos_h=None, sin_h=None):
    """
    Compute the 4 corners of a vehicle's bounding box based on its center (x, y),
    length l, width w, and heading h.

    cos_h/sin_h can be provided to avoid recomputing trigonometry when callers
    need multiple derived quantities from the same heading.
    """
    c = np.cos(h) if cos_h is None else cos_h
    s = np.sin(h) if sin_h is None else sin_h

    offsets = np.array([
        [l * 0.5, w * 0.5],
        [l * 0.5, -w * 0.5],
        [-l * 0.5, w * 0.5],
        [-l * 0.5, -w * 0.5],
    ])
    rotate_matrix = np.array([
        [c, s],
        [-s, c],
    ])
    return np.array([x, y]) + offsets @ rotate_matrix


def get_vehicle_corners_tdm(l, w, h, cos_h=None, sin_h=None):
    """
    Compute the 4 corners of a vehicle relative to its center using the formulas
    from calculate_TDM_MFD. Accept optional cos/sin to save redundant trig.
    """
    c = np.cos(h) if cos_h is None else cos_h
    s = np.sin(h) if sin_h is None else sin_h

    half_l = 0.5 * l
    half_w = 0.5 * w

    return np.array([
        [ half_l * c + half_w * s,  half_l * s - half_w * c],
        [ half_l * c - half_w * s,  half_l * s + half_w * c],
        [-half_l * c + half_w * s, -half_l * s - half_w * c],
        [-half_l * c - half_w * s, -half_l * s + half_w * c],
    ])


def is_ray_intersect_segment(ray_origin_x, ray_origin_y, ray_direction_x, ray_direction_y,
                             segment_start_x, segment_start_y, segment_end_x, segment_end_y):
    """
    Determine whether a ray (origin + direction) intersects with a line segment.
    Returns the distance from the ray origin to the intersection point if one exists,
    otherwise returns None.
    """
    ray_origin = np.array([ray_origin_x, ray_origin_y])
    ray_direction = np.array([ray_direction_x, ray_direction_y])
    segment_start = np.array([segment_start_x, segment_start_y])
    segment_end = np.array([segment_end_x, segment_end_y])

    v1 = ray_origin - segment_start
    v2 = segment_end - segment_start
    v3 = np.array([-ray_direction[1], ray_direction[0]])
    norm_v3 = np.linalg.norm(v3)
    if norm_v3 < 1e-10:
        return None
    v3 = v3 / norm_v3

    dot = np.dot(v2, v3)
    if abs(dot) < 1e-10:
        if abs(np.cross(v1, v2)) < 1e-10:
            t0 = np.dot(segment_start - ray_origin, ray_direction)
            t1 = np.dot(segment_end - ray_origin, ray_direction)
            if t0 >= 0 and t1 >= 0:
                return min(t0, t1)
            if t0 < 0 and t1 < 0:
                return None
            return 0
        return None

    t1 = np.cross(v2, v1) / dot
    t2 = np.dot(v1, v3) / dot

    if 0 <= t2 <= 1:
        return t1
    return None


def safe_round(value, digits):
    """
    Safely round the value to the given number of digits.
    If the value is NaN, it returns NaN.
    """
    return round(value, digits) if not np.isnan(value) else np.nan


def calculate_v_Br(x_A, y_A, v_A, h_A, x_B, y_B, v_B, h_B):
    """
    Calculate the relative speed (v_Br) along the line connecting the centers of the two vehicles.
    A negative v_Br indicates that the vehicles are approaching each other.
    """
    delta_x = x_B - x_A
    delta_y = y_B - y_A
    norm_delta = np.hypot(delta_x, delta_y)
    if norm_delta != 0:
        inv_norm = 1.0 / norm_delta
        unit_x = delta_x * inv_norm
        unit_y = delta_y * inv_norm

        cA = np.cos(h_A)
        sA = np.sin(h_A)
        cB = np.cos(h_B)
        sB = np.sin(h_B)

        velocity_diff_x = v_B * cB - v_A * cA
        velocity_diff_y = v_B * sB - v_A * sA
        v_Br = -(unit_x * velocity_diff_x + unit_y * velocity_diff_y)
    else:
        v_Br = 0
    return v_Br


def calculate_TDM_MFD(x_A, y_A, v_A, h_A, l_A, w_A, x_B, y_B, v_B, h_B, l_B, w_B):
    """
    Calculate the Time-to-Distance Margin (TDM), the In-Depth margin (MFD), and the shortest distance
    among 16 computed vectors (used in the computation of ACT and EI).
    """
    cA = np.cos(h_A)
    sA = np.sin(h_A)
    cB = np.cos(h_B)
    sB = np.sin(h_B)

    v_diff = np.array([
        v_B * cB - v_A * cA,
        v_B * sB - v_A * sA,
    ])
    norm_v_diff = np.linalg.norm(v_diff)
    if norm_v_diff < 1e-12:
        return None, np.nan, np.nan
    theta_B_prime = v_diff / norm_v_diff

    delta = np.array([x_B - x_A, y_B - y_A])
    projection = np.dot(delta, theta_B_prime)
    D_t1 = np.linalg.norm(delta - projection * theta_B_prime)
    AB = delta

    AA = get_vehicle_corners_tdm(l_A, w_A, h_A, cos_h=cA, sin_h=sA)
    BB = get_vehicle_corners_tdm(l_B, w_B, h_B, cos_h=cB, sin_h=sB)

    d_A = np.linalg.norm(AA - np.outer(np.dot(AA, theta_B_prime), theta_B_prime), axis=1)
    d_B = np.linalg.norm(BB - np.outer(np.dot(BB, theta_B_prime), theta_B_prime), axis=1)
    MFD = D_t1 - (np.max(d_A) + np.max(d_B))

    D_B_prime = -projection
    TDM = D_B_prime / norm_v_diff
    InDepth = D_SAFE - MFD

    diff = BB[np.newaxis, :, :] + AB - AA[:, np.newaxis, :]
    norms = np.linalg.norm(diff, axis=2)
    dis_shortest = np.min(norms)

    return TDM, InDepth, dis_shortest
