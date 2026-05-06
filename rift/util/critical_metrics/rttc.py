#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
Relative time-to-collision calculations.
"""
import numpy as np

from .helpers import K_TTC, get_vehicle_bbox, is_ray_intersect_segment


def compute_TTC_lon_1(x_A, y_A, v_A, h_A, l_A, w_A,
                    x_B, y_B, v_B, h_B, l_B, w_B):
    theta_A = np.array([np.cos(h_A), np.sin(h_A)])
    theta_A_perp = np.array([-np.sin(h_A), np.cos(h_A)])
    relative_pos = np.array([x_B - x_A, y_B - y_A])

    S0lon = np.dot(relative_pos, theta_A)
    S0lat = np.dot(relative_pos, theta_A_perp)
    v_B_vector = np.array([v_B * np.cos(h_B), v_B * np.sin(h_B)])
    v_B_lon = np.dot(v_B_vector, theta_A)
    v_B_lat = np.dot(v_B_vector, theta_A_perp)

    if S0lon * (v_A - v_B_lon) > 0:
        ttc_lon_1 = (abs(S0lon) - (l_A + l_B) / 2) / abs(v_A - v_B_lon)
        if abs(S0lat + v_B_lat * ttc_lon_1) <= K_TTC * ((w_A + w_B) / 2) and ttc_lon_1 >= 0:
            return ttc_lon_1
    return np.nan


def compute_TTC_lon_2(x_A, y_A, v_A, h_A, l_A, w_A,
                    x_B, y_B, v_B, h_B, l_B, w_B):
    theta_B = np.array([np.cos(h_B), np.sin(h_B)])
    theta_B_perp = np.array([-np.sin(h_B), np.cos(h_B)])
    relative_pos = np.array([x_A - x_B, y_A - y_B])
    S0lon = np.dot(relative_pos, theta_B)
    S0lat = np.dot(relative_pos, theta_B_perp)

    v_A_vector = np.array([v_A * np.cos(h_A), v_A * np.sin(h_A)])
    v_A_lon = np.dot(v_A_vector, theta_B)
    v_A_lat = np.dot(v_A_vector, theta_B_perp)
    if S0lon * (v_B - v_A_lon) > 0:
        ttc_lon_2 = (abs(S0lon) - (l_A + l_B) / 2) / abs(v_B - v_A_lon)
        if abs(S0lat + v_A_lat * ttc_lon_2) <= K_TTC * ((w_A + w_B) / 2) and ttc_lon_2 >= 0:
            return ttc_lon_2
    return np.nan


def compute_RTTC(x_A, y_A, v_A, h_A, l_A, w_A, x_B, y_B, v_B, h_B, l_B, w_B):
    cA = np.cos(h_A)
    sA = np.sin(h_A)
    cB = np.cos(h_B)
    sB = np.sin(h_B)

    bbox_A = get_vehicle_bbox(x_A, y_A, l_A, w_A, h_A, cos_h=cA, sin_h=sA)
    bbox_B = get_vehicle_bbox(x_B, y_B, l_B, w_B, h_B, cos_h=cB, sin_h=sB)

    v_rel = np.array([v_A * cA - v_B * cB, v_A * sA - v_B * sB])

    DTC = np.nan

    for i in range(4):
        dist_has_negative = False
        for j in range(4):
            dist = is_ray_intersect_segment(
                bbox_A[i][0], bbox_A[i][1],
                v_rel[0], v_rel[1],
                bbox_B[j][0], bbox_B[j][1],
                bbox_B[(j + 1) % 4][0], bbox_B[(j + 1) % 4][1]
            )
            if dist is not None:
                if np.isnan(DTC):
                    DTC = dist
                if dist > 0:
                    DTC = min(DTC, dist)
                if dist < 0:
                    dist_has_negative = True
                if dist_has_negative and dist > 0:
                    return 0

    for i in range(4):
        dist_has_negative = False
        for j in range(4):
            dist = is_ray_intersect_segment(
                bbox_B[i][0], bbox_B[i][1],
                -v_rel[0], -v_rel[1],
                bbox_A[j][0], bbox_A[j][1],
                bbox_A[(j + 1) % 4][0], bbox_A[(j + 1) % 4][1]
            )
            if dist is not None:
                if np.isnan(DTC):
                    DTC = dist
                if dist > 0:
                    DTC = min(DTC, dist)
                if dist < 0:
                    dist_has_negative = True
                if dist_has_negative and dist > 0:
                    return 0

    v_rel_norm = np.linalg.norm(v_rel)
    if not np.isnan(DTC) and DTC >= 0 and v_rel_norm > 1e-12:
        RTTC = DTC / v_rel_norm
        return RTTC
    return np.nan
