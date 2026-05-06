import math
from itertools import combinations
from typing import Optional

import numpy as np

__all__ = [
    'safe_compute_ea',
    'compute_ea',
    'compute_ea_with_shares',
    'compute_global_ea',
    'compute_min_distance',
    'compute_indepth',
    'compute_ttc2d',
    'check_collisions',
    'compute_contrib_shares_centerline',
]


# Collision helper function 1
def get_projection_offsets(length_1, width_1, heading_1, length_2, width_2, heading_2):
    dx_1 = length_1 / 2
    dy_1 = width_1 / 2
    dx_2 = length_2 / 2
    dy_2 = width_2 / 2
    vertices_1 = np.array([
        [dx_1, dy_1],
        [-dx_1, dy_1],
        [-dx_1, -dy_1],
        [dx_1, -dy_1]
    ])
    vertices_2 = np.array([
        [dx_2, dy_2],
        [-dx_2, dy_2],
        [-dx_2, -dy_2],
        [dx_2, -dy_2]
    ])
    rotation_matrix_1 = np.array([
        [np.cos(heading_1), -np.sin(heading_1)],
        [np.sin(heading_1), np.cos(heading_1)]
    ])
    rotation_matrix_2 = np.array([
        [np.cos(heading_2), -np.sin(heading_2)],
        [np.sin(heading_2), np.cos(heading_2)]
    ])
    rotated_vertices_1 = np.dot(vertices_1, rotation_matrix_1.T)
    rotated_vertices_2 = np.dot(vertices_2, rotation_matrix_2.T)
    axes = []
    for i in range(2):
        edge = rotated_vertices_1[i] - rotated_vertices_1[i - 1]
        axis = np.array([-edge[1], edge[0]])
        axes.append(axis / np.linalg.norm(axis))
    for i in range(2):
        edge = rotated_vertices_2[i] - rotated_vertices_2[i - 1]
        axis = np.array([-edge[1], edge[0]])
        axes.append(axis / np.linalg.norm(axis))
    projections_1 = [np.dot(rotated_vertices_1, axis) for axis in axes]
    max_and_min_projections_1 = []
    for i in projections_1:
        max_and_min_projections_1.append([np.min(i), np.max(i)])
    projections_2 = [np.dot(rotated_vertices_2, axis) for axis in axes]
    max_and_min_projections_2 = []
    for i in projections_2:
        max_and_min_projections_2.append([np.min(i), np.max(i)])
    return axes, max_and_min_projections_1, max_and_min_projections_2

# Collision helper function 2
def check_collisions_between_series(A_series, B_series, axes, max_and_min_projections_1, max_and_min_projections_2):
    # A_series holds the vehicle center coordinates
    # Compute projections in parallel with numpy
    proj_A_min_max = []
    proj_B_min_max = []
    for i in range(4):
        proj_A = np.dot(A_series[:, :2], axes[i])
        proj_A_min_max.append([proj_A + max_and_min_projections_1[i][0], proj_A + max_and_min_projections_1[i][1]])
        proj_B = np.dot(B_series[:, :2], axes[i])
        proj_B_min_max.append([proj_B + max_and_min_projections_2[i][0], proj_B + max_and_min_projections_2[i][1]])
    proj_A_min_max = np.array(proj_A_min_max)
    proj_B_min_max = np.array(proj_B_min_max)
    # Check for projection overlap along the 4 separating axes for every pair
    # Parallelized with numpy
    if_collision = []
    for i in range(4):
        if_collision.append(np.logical_not(
            (proj_A_min_max[i][1][:, np.newaxis] < proj_B_min_max[i][0][np.newaxis, :]) | (
                        proj_B_min_max[i][1][np.newaxis, :] < proj_A_min_max[i][0][:, np.newaxis])))
    if_collision = np.array(if_collision)
    if_collision = np.all(if_collision, axis=0)
    return if_collision


# Collision helper function 3
def check_collisions(x_A, y_A, x_B, y_B, h_A, h_B, l_A, w_A, l_B, w_B):
    dist = math.hypot(x_B - x_A, y_B - y_A)
    r_min_ego = 0.5 * min(l_A, w_A)
    r_min_veh = 0.5 * min(l_B, w_B)
    if dist < r_min_ego + r_min_veh + 0.1:  # Heavy overlap with ego, treat as collision
        return True  # Guaranteed collision

    # ---------- 0. Fast bounding-sphere rejection ---------- #
    # Half-diagonal radii
    rA = 0.5 * math.sqrt(l_A * l_A + w_A * w_A)
    rB = 0.5 * math.sqrt(l_B * l_B + w_B * w_B)
    if dist > rA + rB:
        return False  # Guaranteed no collision

    x_A_array, y_A_array = np.array([x_A]), np.array([y_A])
    x_B_array, y_B_array = np.array([x_B]), np.array([y_B])
    axes, max_and_min_projections_1, max_and_min_projections_2 = get_projection_offsets(l_A, w_A, h_A, l_B, w_B, h_B)
    A_series = np.array([x_A_array, y_A_array]).T
    B_series = np.array([x_B_array, y_B_array]).T
    if_collision = check_collisions_between_series(A_series, B_series, axes, max_and_min_projections_1,
                                                   max_and_min_projections_2)
    return bool(np.any(if_collision))



def compute_min_distance(xA, yA, vA, hA, lA, wA, xB, yB, vB, hB, lB, wB, eps: float = 1e-12):

    # ---------------- 1) Pre-compute vehicle corners ----------------
    ca, sa = math.cos(hA), math.sin(hA)          # Heading of A
    cb, sb = math.cos(hB), math.sin(hB)          # Heading of B
    hlA, hwA = 0.5 * lA, 0.5 * wA               # Half length/width of A
    hlB, hwB = 0.5 * lB, 0.5 * wB               # Half length/width of B

    # Corners of A: rear-left, front-left, front-right, rear-right
    Ax0 = xA - hlA * ca - hwA * sa; Ay0 = yA - hlA * sa + hwA * ca
    Ax1 = xA + hlA * ca - hwA * sa; Ay1 = yA + hlA * sa + hwA * ca
    Ax2 = xA + hlA * ca + hwA * sa; Ay2 = yA + hlA * sa - hwA * ca
    Ax3 = xA - hlA * ca + hwA * sa; Ay3 = yA - hlA * sa - hwA * ca

    # Corners of B
    Bx0 = xB - hlB * cb - hwB * sb; By0 = yB - hlB * sb + hwB * cb
    Bx1 = xB + hlB * cb - hwB * sb; By1 = yB + hlB * sb + hwB * cb
    Bx2 = xB + hlB * cb + hwB * sb; By2 = yB + hlB * sb - hwB * cb
    Bx3 = xB - hlB * cb + hwB * sb; By3 = yB - hlB * sb - hwB * cb

    # Corner tuples for looping
    A_pts = ((Ax0, Ay0), (Ax1, Ay1), (Ax2, Ay2), (Ax3, Ay3))
    B_pts = ((Bx0, By0), (Bx1, By1), (Bx2, By2), (Bx3, By3))

    # ---------------- 2) Point-to-segment shortest distance (32 checks) ----------------
    min_d2 = float('inf')        # Minimum squared distance
    cAx = cAy = cBx = cBy = 0.0  # Closest points

    # --- 4 points of A → 4 edges of B
    for px, py in A_pts:
        for i in range(4):
            qx, qy = B_pts[i]
            rx, ry = B_pts[(i + 1) & 3]           # &3 == %4
            wx, wy = rx - qx, ry - qy             # Edge vector
            vx, vy = px - qx, py - qy             # Point-to-edge-start vector
            wlen2 = wx * wx + wy * wy
            t = 0.0 if wlen2 == 0 else (vx * wx + vy * wy) / wlen2
            t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
            cx, cy = qx + t * wx, qy + t * wy     # Closest point
            dx, dy = px - cx, py - cy
            d2 = dx * dx + dy * dy
            if d2 < min_d2:
                min_d2, cAx, cAy, cBx, cBy = d2, px, py, cx, cy

    # --- 4 points of B → 4 edges of A
    for px, py in B_pts:
        for i in range(4):
            qx, qy = A_pts[i]
            rx, ry = A_pts[(i + 1) & 3]
            wx, wy = rx - qx, ry - qy
            vx, vy = px - qx, py - qy
            wlen2 = wx * wx + wy * wy
            t = 0.0 if wlen2 == 0 else (vx * wx + vy * wy) / wlen2
            t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
            cx, cy = qx + t * wx, qy + t * wy
            dx, dy = px - cx, py - cy
            d2 = dx * dx + dy * dy
            if d2 < min_d2:
                min_d2, cAx, cAy, cBx, cBy = d2, cx, cy, px, py

    min_distance = math.sqrt(min_d2)

    # ---------------- 3) Compute v_closest ----------------
    dx = cBx - cAx
    dy = cBy - cAy
    norm = math.hypot(dx, dy)
    if norm < eps:                       # Coincident vertices / already colliding
        v_closest = 0.0
    else:
        nx, ny = dx / norm, dy / norm    # Unit shortest vector
        rvx = vB * cb - vA * ca          # Relative velocity components
        rvy = vB * sb - vA * sa
        v_closest = -(rvx * nx + rvy * ny)

    return (min_distance, ((cAx, cAy), (cBx, cBy)), v_closest)


def compute_indepth(xA, yA, vA, hA, lA, wA, xB, yB, vB, hB, lB, wB, eps=1e-9):

    cosA, sinA = math.cos(hA), math.sin(hA)
    cosB, sinB = math.cos(hB), math.sin(hB)

    dvx = vB * cosB - vA * cosA
    dvy = vB * sinB - vA * sinA
    vrel = math.hypot(dvx, dvy)
    if vrel < eps:
        return 0.0
    nx, ny = -dvy / vrel, dvx / vrel          # Normal n

    # Distance from centroid line to velocity axis
    dx, dy = xB - xA, yB - yA
    D_t1 = abs(dx * nx + dy * ny)

    def d_max(c, s, hl, hw):
        # Dot products of body axes with n
        p =  c * nx + s * ny           # u · n
        q = -s * nx + c * ny           # v · n
        return abs(hl * p) + abs(hw * q)

    dA = d_max(cosA, sinA, 0.5 * lA, 0.5 * wA)
    dB = d_max(cosB, sinB, 0.5 * lB, 0.5 * wB)

    return -(D_t1 - dA - dB)

# ════════════════════  1. Utility functions (shared across modules)  ════════════════════
def is_ray_intersect_segment(ray_origin_x, ray_origin_y, ray_direction_x, ray_direction_y,
                             segment_start_x, segment_start_y, segment_end_x, segment_end_y):
    ray_origin    = np.array([ray_origin_x, ray_origin_y])
    ray_direction = np.array([ray_direction_x, ray_direction_y])
    segment_start = np.array([segment_start_x, segment_start_y])
    segment_end   = np.array([segment_end_x,   segment_end_y])

    dir_norm = np.linalg.norm(ray_direction)
    if dir_norm < 1e-12:        # Degenerate direction
        return None

    v1 = ray_origin - segment_start
    v2 = segment_end - segment_start
    v3 = np.array([-ray_direction[1], ray_direction[0]]) / dir_norm   # Unit normal

    dot = np.dot(v2, v3)

    # ---------- ① Parallel / collinear ----------
    if abs(dot) < 1e-10:
        if abs(np.cross(v1, v2)) < 1e-10:     # Collinear
            # **Change**: project using normalized direction
            proj0 = np.dot(segment_start - ray_origin, ray_direction) / dir_norm
            proj1 = np.dot(segment_end   - ray_origin, ray_direction) / dir_norm
            if proj0 >= 0 and proj1 >= 0:
                return min(proj0, proj1)
            if proj0 < 0 and proj1 < 0:
                return None
            return 0.0                          # Endpoint lies on the ray
        return None                             # Parallel but not collinear

    # ---------- ② Regular intersection ----------
    t1 = np.cross(v2, v1) / dot                # True distance (m)
    t2 = np.dot(v1, v3)   / dot                # Segment parameter in [0,1]?
    if 0 <= t2 <= 1 and t1 >= 0:
        return t1
    return None


# def is_ray_intersect_segment(ray_origin_x, ray_origin_y, ray_direction_x, ray_direction_y,
#                              segment_start_x, segment_start_y, segment_end_x, segment_end_y):
#     """
#     True distance from ray origin to the nearest ray–segment intersection (m).
#     Returns None when no intersection exists.
#     """
#     ray_origin    = np.array([ray_origin_x, ray_origin_y])
#     ray_direction = np.array([ray_direction_x, ray_direction_y])
#     segment_start = np.array([segment_start_x, segment_start_y])
#     segment_end   = np.array([segment_end_x,   segment_end_y])
#
#     dir_norm = np.linalg.norm(ray_direction)
#     if dir_norm < 1e-12:        # Degenerate direction
#         return None
#
#     v1 = ray_origin - segment_start
#     v2 = segment_end - segment_start
#     v3 = np.array([-ray_direction[1], ray_direction[0]]) / dir_norm   # Unit normal
#
#     dot = np.dot(v2, v3)
#
#     # ---------- ① Parallel / collinear ----------
#     if abs(dot) < 1e-10:
#         if abs(np.cross(v1, v2)) < 1e-10:     # Collinear
#             # **Change**: project using normalized direction
#             proj0 = np.dot(segment_start - ray_origin, ray_direction) / dir_norm
#             proj1 = np.dot(segment_end   - ray_origin, ray_direction) / dir_norm
#             if proj0 >= 0 and proj1 >= 0:
#                 return min(proj0, proj1)
#             if proj0 < 0 and proj1 < 0:
#                 return None
#             return 0.0                          # Endpoint lies on the ray
#         return None                             # Parallel but not collinear
#
#     # ---------- ② Regular intersection ----------
#     t1 = np.cross(v2, v1) / dot                # True distance (m)
#     t2 = np.dot(v1, v3)   / dot                # Segment parameter in [0,1]?
#     if 0 <= t2 <= 1 and t1 >= 0:
#         return t1
#     return None


def is_ray_intersect_segment(
    ray_origin_x: float, ray_origin_y: float,
    ray_direction_x: float, ray_direction_y: float,
    segment_start_x: float, segment_start_y: float,
    segment_end_x: float, segment_end_y: float,
    eps_dir: float = 1e-12,
    eps_parallel: float = 1e-10,
    eps_collinear: float = 1e-10,
    eps_hit: float = 1e-12,
) -> Optional[float]:
    """
    Compute the true distance (m) from the ray origin to the nearest ray–segment
    intersection; return None if there is no intersection.

    Notes:
    - The ray is defined by (ray_origin, ray_direction); the direction need not be unit.
    - If collinear with the segment, returns the nearest forward endpoint projection, or
        0.0 when the origin lies on the ray through the segment.
    - Adds tolerances for numerical robustness and snaps small negative hits to 0.0.
    """
    ray_origin    = np.array([ray_origin_x,    ray_origin_y],    dtype=float)
    ray_direction = np.array([ray_direction_x, ray_direction_y], dtype=float)
    segment_start = np.array([segment_start_x, segment_start_y], dtype=float)
    segment_end   = np.array([segment_end_x,   segment_end_y],   dtype=float)

    dir_norm = np.linalg.norm(ray_direction)
    if dir_norm < eps_dir:
        return None  # Degenerate ray direction

    v1 = ray_origin - segment_start
    v2 = segment_end - segment_start
    v2_norm = np.linalg.norm(v2)
    if v2_norm < eps_dir:
        # Segment collapses to a point: only check if it lies in the forward ray
        proj = np.dot(segment_start - ray_origin, ray_direction) / dir_norm
        return float(proj) if proj >= -eps_hit else None

    # Unit normal (orthogonal to ray_direction)
    v3 = np.array([-ray_direction[1], ray_direction[0]], dtype=float) / dir_norm

    dot = float(np.dot(v2, v3))

    # ---------- Parallel / collinear ----------
    if abs(dot) < eps_parallel:
        # Collinear check: 2D cross product near zero
        if abs(np.cross(v1, v2)) < eps_collinear:
            proj0 = float(np.dot(segment_start - ray_origin, ray_direction) / dir_norm)
            proj1 = float(np.dot(segment_end   - ray_origin, ray_direction) / dir_norm)
            # Three cases
            if proj0 >= -eps_hit and proj1 >= -eps_hit:
                return float(min(max(0.0, proj0), max(0.0, proj1)))  # Nearest forward endpoint
            if proj0 < -eps_hit and proj1 < -eps_hit:
                return None
            return 0.0  # Origin lies on the collinear segment or near an endpoint
        return None  # Parallel but not collinear

    # ---------- Regular intersection ----------
    # Note: np.cross for 2D vectors returns the scalar z-component
    t1 = float(np.cross(v2, v1) / dot)  # True distance along the ray (m)
    t2 = float(np.dot(v1, v3)   / dot)  # Segment parameter

    if -eps_hit <= t2 <= 1.0 + eps_hit and t1 >= -eps_hit:
        return 0.0 if t1 < 0.0 else t1
    return None


def compute_ttc2d(x_A, y_A, v_A, h_A, l_A, w_A, x_B, y_B, v_B, h_B, l_B, w_B):
    """2D TTC and DTC computation; returns (nan, nan, nan) when no intersection."""
    rot_A = np.array([[np.cos(h_A), np.sin(h_A)],
                      [-np.sin(h_A), np.cos(h_A)]])
    rot_B = np.array([[np.cos(h_B), np.sin(h_B)],
                      [-np.sin(h_B), np.cos(h_B)]])
    bbox_A = np.array([x_A, y_A]) + np.dot(
        np.array([[ l_A/2,  w_A/2],
                  [ l_A/2, -w_A/2],
                  [-l_A/2, -w_A/2],
                  [-l_A/2,  w_A/2]]), rot_A)
    bbox_B = np.array([x_B, y_B]) + np.dot(
        np.array([[ l_B/2,  w_B/2],
                  [ l_B/2, -w_B/2],
                  [-l_B/2, -w_B/2],
                  [-l_B/2,  w_B/2]]), rot_B)

    v_A_vec = np.array([v_A*np.cos(h_A), v_A*np.sin(h_A)])
    v_B_vec = np.array([v_B*np.cos(h_B), v_B*np.sin(h_B)])
    v_rel   = v_A_vec - v_B_vec
    DTC     = np.nan

    # A→B
    for i in range(4):
        neg_flag = False
        for j in range(4):
            dist = is_ray_intersect_segment(
                *bbox_A[i], *v_rel, *bbox_B[j], *bbox_B[(j+1)%4])
            if dist is not None:
                if np.isnan(DTC) or (0 < dist < DTC): DTC = dist
                if dist < 0: neg_flag = True
                if neg_flag and dist > 0: return 0, 0, np.linalg.norm(v_rel)
    # B→A
    for i in range(4):
        neg_flag = False
        for j in range(4):
            dist = is_ray_intersect_segment(
                *bbox_B[i], *(-v_rel), *bbox_A[j], *bbox_A[(j+1)%4])
            if dist is not None:
                if np.isnan(DTC) or (0 <= dist < DTC): DTC = dist
                if dist < 0: neg_flag = True
                if neg_flag and dist > 0: return 0, 0, np.linalg.norm(v_rel)

    if not np.isnan(DTC) and np.linalg.norm(v_rel) > 1e-12:
        TTC2D = DTC / np.linalg.norm(v_rel)
        return TTC2D, DTC, np.linalg.norm(v_rel)
    return np.nan, np.nan, np.nan


def compute_contrib_shares_centerline(xA, yA, vA, hA, xB, yB, vB, hB, eps: float = 1e-9):
    """
    Decompose closing contribution along the centerline connecting B→A.

    n = (pA - pB) / ||pA - pB|| (points from B to A)
    closing = uB - uA, where u = v · n
    Returns (shareA, shareB, closing); if closing ≤ 0, shares are (0, 0).
    """
    rx = float(xA) - float(xB)
    ry = float(yA) - float(yB)
    dist = math.hypot(rx, ry)
    if dist < eps:
        return 0.0, 0.0, 0.0

    nx = rx / dist
    ny = ry / dist

    vAx = float(vA) * math.cos(float(hA))
    vAy = float(vA) * math.sin(float(hA))
    vBx = float(vB) * math.cos(float(hB))
    vBy = float(vB) * math.sin(float(hB))

    uA = vAx * nx + vAy * ny
    uB = vBx * nx + vBy * ny

    closing = uB - uA
    if closing <= 0.0:
        return 0.0, 0.0, closing

    cA = max(0.0, -uA)
    cB = max(0.0,  uB)
    denom = cA + cB
    if denom < eps:
        return 0.0, 0.0, closing

    shareA = cA / denom
    shareB = cB / denom
    if shareA > 0.5:
        shareA = 0.5
    elif shareB > 0.5:
        shareB = 0.5
    
    return shareA, shareB, closing


# ====================== EA computation helpers =====================
# Functions 1+2; take the minimum for single step-barrier solving.
# EA function 1: radial optimum for a single step barrier
def compute_radial_solution(d_R, v_R):
    """Radial solution (a_T = 0)."""
    a_R = v_R**2 / (2 * d_R)
    a_T = 0.0
    f   = a_R**2 + a_T**2
    sqrt_f = math.sqrt(f)
    label = "Radial segment (a_T = 0)"
    return label, a_R, a_T, f, sqrt_f

# EA function 2: tangential optimum for a single step barrier
def compute_tangential_solutions(d_R, d_T, v_R):
    """Three tangential candidates and the best among them."""
    c1 = v_R * math.sqrt(2 / d_T)
    c2 = -d_R / d_T
    A = 2 * (c2**2 + 1)
    B = 3 * c1 * c2
    C = c1**2
    delta = B**2 - 4*A*C
    tangents = []  # Holds 0–2 analytic minima plus 1 geometric candidate
    # 1-2: analytic minima
    if d_R**2 >= 8 * d_T**2:
        # print(f"Discriminant Δ = {delta:.6f}")
        sqrt_delta = math.sqrt(delta)
        for i, sign in enumerate([1, -1], start=1):
            x = (-B + sign * sqrt_delta) / (2 * A)
            if x > 0:
                a_T = x**2
                a_R = c1 * x + c2 * a_T
                f_val = a_R**2 + a_T**2
                sqrt_f = math.sqrt(f_val)
                label = f"Analytic minimum candidate {i}"
                tangents.append((label, a_R, a_T, f_val, sqrt_f))
    # 3: geometric candidate
    a_R_geo = v_R**2 / (2 * d_R)
    a_T_geo = d_T * v_R**2 / (2 * d_R**2)
    f_geo   = (v_R**4) / (4 * d_R**2) * (1 + (d_T**2)/(d_R**2))
    sqrt_f_geo = math.sqrt(f_geo)
    tangents.append(("Geometric candidate", a_R_geo, a_T_geo, f_geo, sqrt_f_geo))

    best = min(tangents, key=lambda t: t[3])  # best is a 5-tuple
    return tangents, best

# EA function 3: intersection of two step barriers as a candidate optimum
def compute_intersection(d_R1, d_T1, d_R2, d_T2, v_R):
    # Step 1: if d_R1 > d_R2, swap
    if d_R1 > d_R2:
        d_R1, d_R2 = d_R2, d_R1
        d_T1, d_T2 = d_T2, d_T1
    # Step 2: ensure d_R1 != d_R2
    if abs(d_R1 - d_R2) < 1e-8:
        return None
    # Step 3: require d_T1/d_R1^2 < d_T2/d_R2^2
    ratio1 = d_T1 / (d_R1 ** 2)
    ratio2 = d_T2 / (d_R2 ** 2)
    if ratio1 >= ratio2:
        return None
    # Begin analytic computation
    denom      = (d_R1 / d_T1) - (d_R2 / d_T2)
    sqrt_diff  = math.sqrt(2 / d_T1) - math.sqrt(2 / d_T2)
    if denom == 0 or sqrt_diff == 0:
        return None
    a_T_star = (v_R * sqrt_diff / denom) ** 2
    lower_bound_1 = d_T1 * v_R ** 2 / (2 * d_R1 ** 2)
    lower_bound_2 = d_T2 * v_R ** 2 / (2 * d_R2 ** 2)
    lower_bound   = max(lower_bound_1, lower_bound_2)
    if a_T_star >= lower_bound:
        sqrt_term = math.sqrt(2 * a_T_star / d_T1)
        a_R_star  = v_R * sqrt_term - (d_R1 / d_T1) * a_T_star
        return a_R_star, a_T_star
    # Second phase: check if L1 intersects T² analytically
    T2_const = v_R ** 2 / (2 * d_R2)
    # Let x = sqrt(a_T), a_T = x², substitute into the equation
    A = d_R1 / d_T1
    B = -v_R * math.sqrt(2 / d_T1)
    C = T2_const
    delta = B**2 - 4*A*C
    if delta < 0:
        return None
    sqrt_delta = math.sqrt(delta)
    for x in [(-B + sqrt_delta) / (2*A), (-B - sqrt_delta) / (2*A)]:
        if x > 0:
            a_T_alt = x**2
            if lower_bound_1 <= a_T_alt < lower_bound_2:
                a_R_alt = T2_const
                return a_R_alt, a_T_alt
    return None


# EA function 4: determine whether candidate (aR, aT) lies outside all step-barrier safety curves
def is_outer_point_except(aR, aT, d_Rs, d_Ts, v_R, idxs, excl):
    for idx in idxs:
        if idx in excl:  # Skip the curve that owns this candidate
            continue
        dR, dT = d_Rs[idx], d_Ts[idx]
        if dT == 0:
            aR_cmp = v_R ** 2 / (2 * dR)  # a_R on the step-barrier boundary
        else:
            if aR >= v_R ** 2 / (2 * dR) + 1e-12:  # Quick outside check: beyond radial point => outside
                continue
            aR_cmp = v_R * math.sqrt(2*aT/dT) - (dR/dT)*aT  # Boundary a_R using candidate a_T
        if aR <= aR_cmp + 1e-12:  # Candidate lies inside another boundary
            return False
    return True


# EA function 5: general case for sb_count ≥ 2 — (1) collect candidates; (2) filter outer points; (3) compare with radial
def compute_case_general(d_Rs, d_Ts, v_R, has_SB0):
    offset = 1 if has_SB0 else 0
    idxs   = list(range(offset, len(d_Rs)))
    # 1) Radial optimum: only for the smallest d_R step barrier
    rad_lbl, aR_rad, aT_rad, f_rad, sqrt_rad = compute_radial_solution(d_Rs[0], v_R)
    # 2) Tangential optima: each S.B.'s tangential optimum plus pairwise intersections
    candidates = []  # Container for tangential solutions
    # 2.1 Tangential optimum for each S.B.
    for k_idx, sb_idx in enumerate(idxs, start=1):
        _, best = compute_tangential_solutions(d_Rs[sb_idx], d_Ts[sb_idx], v_R)
        lbl, aR_t, aT_t, f_t, sqrt_t = best
        candidates.append((f"tan_SB{k_idx}", aR_t, aT_t, f_t, sqrt_t, {sb_idx}))  # Tracks owning SB
    # 2.2 Intersections for every S.B. pair
    for i, j in combinations(idxs, 2):
        pt = compute_intersection(d_Rs[i], d_Ts[i], d_Rs[j], d_Ts[j], v_R)
        if pt is None:
            raise RuntimeError(f"SB{i}/SB{j} intersection expected but not found; check preprocessing")
        aR_ij, aT_ij = pt
        f_ij = aR_ij**2 + aT_ij**2
        candidates.append((f"i{i}-{j}", aR_ij, aT_ij, f_ij, math.sqrt(f_ij), {i, j}))  # Belongs to two SBs
    # 3) Drop points inside any safety boundary
    outer = [c for c in candidates if is_outer_point_except(c[1], c[2], d_Rs, d_Ts, v_R, idxs, c[5])]
    if not outer:
        raise RuntimeError("No outer candidate found; check SB data or algorithm.")
    best_outer = min(outer, key=lambda x: x[3])
    # 4) Compare against radial solution
    best = (rad_lbl, aR_rad, aT_rad, f_rad, sqrt_rad) if f_rad <= best_outer[3] else best_outer[:5]
    return best


# EA function 5 variant: core for upper/lower single-mode avoidance.
def process_step_barrier_list(d_Rs, d_Ts, label, v_R):
    if len(d_Rs) == 0:  # No barriers: no avoidance needed (kept for robustness)
        return (f"{label}-no-risk", 0.0, 0.0, 0.0, 0.0)
    has_SB0  = (d_Ts[0] == 0)
    sb_count = len(d_Rs) - (1 if has_SB0 else 0)  # Number of non-radial step barriers
    if sb_count == 0:  # Only SB0 exists
        return compute_radial_solution(d_Rs[0], v_R)
    elif sb_count == 1:  # SB0 plus one regular SB
        radial = compute_radial_solution(d_Rs[0], v_R)
        idx1   = 1 if (has_SB0 and len(d_Rs) > 1) else 0
        _, aR_t, aT_t, f_t, _ = compute_tangential_solutions(d_Rs[idx1], d_Ts[idx1], v_R)[1]
        tangential = ("Tangential optimum", aR_t, aT_t, f_t, math.sqrt(f_t))
        return radial if radial[3] <= f_t else tangential
    else:  # General sb_count ≥ 2 case
        return compute_case_general(d_Rs, d_Ts, v_R, has_SB0)


# EA function 6: (1) keep only the largest d_T per d_R; (2) retain more critical SBs
def select_critical_step_barrier(d_R_list, d_T_list, label):
    if len(d_R_list) == 0:  # Guard for empty input
        return np.array([]), np.array([])
    # 1. For identical d_R, keep the maximal d_T
    unique_pairs = {}
    for dR, dT in zip(d_R_list, d_T_list):
        unique_pairs[dR] = max(dT, unique_pairs.get(dR, -np.inf))
    d_Rs, d_Ts = map(np.array, zip(*sorted(unique_pairs.items())))

    # 2. Dominance filtering
    to_remove = []
    for i, (dRi, dTi) in enumerate(zip(d_Rs, d_Ts)):
        for j, (dRj, dTj) in enumerate(zip(d_Rs, d_Ts)):
            if i >= j:
                continue
            cond1 = (dTi / dRi**2) >= (dTj / dRj**2)
            cond2 = dRi <= dRj
            if cond1 and cond2:
                to_remove.append(j)

    d_Rs_f = np.delete(d_Rs, sorted(set(to_remove)))
    d_Ts_f = np.delete(d_Ts, sorted(set(to_remove)))

    return d_Rs_f, d_Ts_f


# ════════════════════  2. Module: optimal EA computation  ════════════════════
# EA function 7: main routine for transforms, point search, and step-barrier pairing (upper/lower avoidance logic lives here).
def compute_global_ea(xA, yA, vA, hA, lA, wA, xB, yB, vB, hB, lB, wB):

    #  Helper 1: rectangle edges/normals for 12/24/48 sampled points
    def _edges_and_normals(x, y, h, L, W):
        """Return (edges, normals); edges lists vertices along the four sides."""
        c, s = math.cos(h), math.sin(h)
        hl, hw = 0.5 * L, 0.5 * W
        # 4 corners
        p1 = (x + hl * c - hw * s, y + hl * s + hw * c)  # front-left
        p2 = (x + hl * c + hw * s, y + hl * s - hw * c)  # front-right
        p3 = (x - hl * c + hw * s, y - hl * s - hw * c)  # rear-right
        p4 = (x - hl * c - hw * s, y - hl * s + hw * c)  # rear-left
        # Side midpoints
        p5 = ((p1[0] + p4[0]) * 0.5, (p1[1] + p4[1]) * 0.5)
        p6 = ((p2[0] + p3[0]) * 0.5, (p2[1] + p3[1]) * 0.5)
        # Edge midpoints
        p7 = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
        p8 = ((p2[0] + p6[0]) * 0.5, (p2[1] + p6[1]) * 0.5)
        p9 = ((p6[0] + p3[0]) * 0.5, (p6[1] + p3[1]) * 0.5)
        p10 = ((p3[0] + p4[0]) * 0.5, (p3[1] + p4[1]) * 0.5)
        p11 = ((p4[0] + p5[0]) * 0.5, (p4[1] + p5[1]) * 0.5)
        p12 = ((p5[0] + p1[0]) * 0.5, (p5[1] + p1[1]) * 0.5)

        edges = (
            (p1, p7, p2),  # Front  (wide side)
            (p2, p8, p6, p9, p3),  # Right  (long side)
            (p3, p10, p4),  # Rear
            (p4, p11, p5, p12, p1)  # Left
        )
        normals = ((c, s), (s, -c), (-c, -s), (-s, c))
        return edges, normals

    #  Helper 2: sample along a segment
    def _sample_segment(a, b, mode):
        """Sample along segment ab according to mode."""
        if mode == 'v':  # Endpoints only
            return [a]
        elif mode == 'vm':  # Endpoints + one midpoint
            m = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
            return [a, m]
        elif mode == 'vm2':  # Endpoints + midpoint + finer subdivision
            m = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
            q = ((a[0] + m[0]) * 0.5, (a[1] + m[1]) * 0.5)
            r = ((m[0] + b[0]) * 0.5, (m[1] + b[1]) * 0.5)
            return [a, q, m, r]
        else:
            raise ValueError("mode must be 'v' | 'vm' | 'vm2'")

    #  Helper 3: collect sampled points from selected edges
    def _collect_points(edges, idxs, mode):
        seen, out = set(), []
        for idx in idxs:
            e = edges[idx]
            for i in range(len(e) - 1):
                for pt in _sample_segment(e[i], e[i + 1], mode):
                    key = (round(pt[0], 12), round(pt[1], 12))
                    if key not in seen:
                        seen.add(key)
                        out.append(pt)
            # Add the last endpoint of this edge
            end = e[-1]
            k_end = (round(end[0], 12), round(end[1], 12))
            if k_end not in seen:
                seen.add(k_end)
                out.append(end)
        return np.array(out)

    #  Helper 4 (main): get sampled corners on illuminated edges
    def get_corners(x, y, h, L, W, light_side='right', density=24):
        # 1) Build edges and outward normals
        edges, normals = _edges_and_normals(x, y, h, L, W)

        # 2) Pick illuminated edges (light from +x or -x)
        Lx = 1.0 if light_side == 'right' else -1.0
        illum = [i for i, n in enumerate(normals) if n[0] * Lx > 1e-12]

        # 3) Map density to sampling mode
        mode_map = {12: 'v', 24: 'vm', 48: 'vm2'}
        if density not in mode_map:
            raise ValueError("density must be 12 / 24 / 48")
        mode = mode_map[density]

        # 4) Sample and deduplicate
        return _collect_points(edges, illum, mode)

    phi1 = math.atan2(vB * math.sin(hB) - vA * math.sin(hA),
                      vB * math.cos(hB) - vA * math.cos(hA))
    xA_p = (xA - xB) * math.cos(phi1) + (yA - yB) * math.sin(phi1)
    yA_p = -(xA - xB) * math.sin(phi1) + (yA - yB) * math.cos(phi1)
    hA_p = hA - phi1
    xB_p, yB_p, hB_p = 0.0, 0.0, hB - phi1

    # 12/24/48 point sampling (fast path)
    A_corners_new = get_corners(xA_p, yA_p, hA_p, lA, wA, light_side='left', density=24)
    B_corners_new = get_corners(xB_p, yB_p, hB_p, lB, wB, light_side='right', density=24)

    # Print vertices (if needed)
    np.set_printoptions(precision=3, suppress=True)
    # —————————————————— ② Determine upper/lower avoidance class & collect pairs ——————————————————
    np.set_printoptions(precision=3, suppress=True)
    xA_vals, yA_vals = A_corners_new[:, 0], A_corners_new[:, 1]
    xB_vals, yB_vals = B_corners_new[:, 0], B_corners_new[:, 1]

    upper_exists = lower_exists = False
    warning_flag, warning_msg = False, ""

    if xA_vals.max() <= xB_vals.min():  # If A's rightmost point is left of B's leftmost, avoidance already satisfied
        warning_flag = True
        warning_msg = "[Warning] max(x_A) ≤ min(x_B) → invalid data; neither class exists"
    else:
        if xA_vals.min() > xB_vals.max():  # If A's leftmost point is to the right of B's rightmost, both modes are feasible
            upper_exists = lower_exists = True
        else:  # Otherwise, one mode must be infeasible
            idx_min_xA = np.argmin(xA_vals)  # Index of A's leftmost point
            idx_max_xB = np.argmax(xB_vals)
            if yA_vals[idx_min_xA] > yB_vals[idx_max_xB]:  # Leftmost A above rightmost B ⇒ upper avoidance feasible
                upper_exists = True
            elif yA_vals[idx_min_xA] < yB_vals[idx_max_xB]:  # Leftmost A below rightmost B ⇒ lower avoidance feasible
                lower_exists = True
            else:
                warning_flag = True
                warning_msg = "[Warning] min(x_A) and max(x_B) share height → invalid data; neither class exists"

    if warning_flag:
        print(warning_msg)

    # —————————————————— ③ Valid pairs upper_pairs / lower_pairs ——————————————————
    upper_pairs, lower_pairs = [], []  # (i, j, d_R, d_T)
    if upper_exists:
        for i, (xAi, yAi) in enumerate(A_corners_new, 1):
            for j, (xBj, yBj) in enumerate(B_corners_new, 1):
                if (xAi > xBj) and (yAi < yBj):  # A is to the right and below B
                    upper_pairs.append((i, j, xAi - xBj, yBj - yAi))  # Store tuple into upper_pairs

    # For lower avoidance, using yAi - yBj keeps d_T positive for the shared solver; a_T flips internally for lower mode.
    if lower_exists:
        for i, (xAi, yAi) in enumerate(A_corners_new, 1):
            for j, (xBj, yBj) in enumerate(B_corners_new, 1):
                if (xAi > xBj) and (yAi > yBj):  # A is to the right and above B
                    lower_pairs.append((i, j, xAi - xBj, yAi - yBj))

    # Insert base pair (pure radial)
    _, DTC, v_rel_mag = compute_ttc2d(xA, yA, vA, hA, lA, wA, xB, yB, vB, hB, lB, wB)
    if not np.isnan(DTC):
        upper_pairs.insert(0, ("0", "0", DTC, 0))  # Pair 0 encodes the base radial pair
        lower_pairs.insert(0, ("0", "0", DTC, 0))
    # else:
    #     print("[Warning] DTC computation failed; base pair not inserted")

    # —————————————————— ④ Convert to ndarray and prune dominated pairs ——————————————————
    d_Rs_up_raw = np.array([round(p[2], 7) for p in upper_pairs], dtype=float)
    d_Ts_up_raw = np.array([round(p[3], 7) for p in upper_pairs], dtype=float)
    d_Rs_lo_raw = np.array([round(p[2], 7) for p in lower_pairs], dtype=float)
    d_Ts_lo_raw = np.array([round(p[3], 7) for p in lower_pairs], dtype=float)

    def print_pairs(title, pairs, dR, dT):
        if not pairs:
            return
    print_pairs("A upper", upper_pairs, d_Rs_up_raw, d_Ts_up_raw)
    print_pairs("A lower", lower_pairs, d_Rs_lo_raw, d_Ts_lo_raw)

    # No pairs ⇒ no risk
    if (not upper_pairs) and (not lower_pairs):      # Guard
        return ("no-risk", 0.0, 0.0, 0.0, 0.0)

    # Filter & (optionally) print
    d_Rs_up, d_Ts_up = select_critical_step_barrier(d_Rs_up_raw, d_Ts_up_raw, 'Upper')
    d_Rs_lo, d_Ts_lo = select_critical_step_barrier(d_Rs_lo_raw, d_Ts_lo_raw, 'Lower')

    # —— 3) Optimal EA —— -------------------------------------------------------
    upper_best = process_step_barrier_list(d_Rs_up, d_Ts_up, 'Upper', v_rel_mag)
    lower_best = process_step_barrier_list(d_Rs_lo, d_Ts_lo, 'Lower', v_rel_mag)
    if upper_best[3] <= lower_best[3]:
        final = upper_best
    else:
        final = lower_best
    return final

# EA function 8: main routine combining preconditions and EA solving
def safe_compute_ea(xA, yA, vA, hA, lA, wA, xB, yB, vB, hB, lB, wB, verbose: bool = False):
    try:
        # 1) SAT collision check
        if check_collisions(xA, yA, xB, yB, hA, hB, lA, wA, lB, wB):
            if verbose:
                print("[EA] geometry already overlapping; returning 99.9")
            return 99.9

        # 2) InDepth
        indepth = compute_indepth(xA, yA, vA, hA, lA, wA, xB, yB, vB, hB, lB, wB)
        if indepth <= 0:
            if verbose:
                print("[EA] indepth non-positive; returning 0")
            return 0.0

        # 3) Closing-in rate
        shortest_distance, _, v_closest = compute_min_distance(
            xA, yA, vA, hA, lA, wA,
            xB, yB, vB, hB, lB, wB
        )
        if v_closest <= 0:
            if verbose:
                print("[EA] vehicles not approaching; returning 0")
            return 0.0

        # 4) Compute EA normally
        res = compute_global_ea(xA, yA, vA, hA, lA, wA, xB, yB, vB, hB, lB, wB)
        ea = res[4] if not np.isnan(res[4]) else 0.0
        return ea

    except Exception:
        # Treat failures as no-risk to avoid crashing callers.
        return 0.0


_EA_KEY_MAP = {
    'x_A': 'xA', 'y_A': 'yA', 'v_A': 'vA', 'h_A': 'hA', 'l_A': 'lA', 'w_A': 'wA',
    'x_B': 'xB', 'y_B': 'yB', 'v_B': 'vB', 'h_B': 'hB', 'l_B': 'lB', 'w_B': 'wB',
}


def _normalize_ea_kwargs(kwargs):
    """Accept legacy snake_case keys and map them to the camel-ish signature."""
    if not kwargs:
        return kwargs
    normalized = {}
    for key, val in kwargs.items():
        normalized[_EA_KEY_MAP.get(key, key)] = val
    return normalized


def compute_ea(*args, **kwargs):
    """Public wrapper that mirrors safe_compute_ea but accepts x_A/y_A style keys."""
    if kwargs:
        kwargs = _normalize_ea_kwargs(kwargs)
    return safe_compute_ea(*args, **kwargs)


def compute_ea_with_shares(*args, **kwargs):
    """
    Compute EA plus contribution shares along the centerline.

    Returns (EA, EA_A, EA_B, shareA, shareB, closing).
    EA_A/B are EA apportioned to A/B with a factor 2.0 for symmetry, without
    altering the base EA computation.
    """
    if kwargs:
        kwargs = _normalize_ea_kwargs(kwargs)

    verbose = kwargs.pop('verbose', False)
    EA = safe_compute_ea(*args, verbose=verbose, **kwargs)

    # Extract positional or keyword parameters needed for shares
    params = list(args[:12])
    if len(params) < 12:
        for key in ('xA', 'yA', 'vA', 'hA', 'lA', 'wA', 'xB', 'yB', 'vB', 'hB', 'lB', 'wB'):
            params.append(kwargs.get(key))
    if len(params) < 12 or any(p is None for p in params[:12]):
        # Missing inputs; fall back to zeroed shares
        return EA, 0.0, 0.0, 0.0, 0.0, 0.0

    xA, yA, vA, hA, lA, wA, xB, yB, vB, hB, lB, wB = params[:12]
    shareA, shareB, closing = compute_contrib_shares_centerline(xA, yA, vA, hA, xB, yB, vB, hB)
    EA_A = EA * shareA * 2.0
    EA_B = EA * shareB * 2.0
    return EA, EA_A, EA_B, shareA, shareB, closing


# ════════════════════  5. Main  ════════════════════
def main():
    # —— Input 12 parameters (editable) ——
    # xA, yA, vA, hA, lA, wA = -5.06, -13.21, 0, 0.96, 4.8, 1.8
    # xB, yB, vB, hB, lB, wB = -6.06, -14.21, 0, 0.96, 4.8, 1.8

    # xA, yA, vA, hA, lA, wA = 130.18525, -43.44066, 8.546, -1.7665, 4.18018, 1.94972
    # xB, yB, vB, hB, lB, wB = 161.82964, -45.77261, 19.9786, -2.7895, 4.55838, 1.97376


    xA, yA, vA, hA, lA, wA = 125.915, -18.44, 34.12, 3.14159265358979, 5.05, 1.92
    xB, yB, vB, hB, lB, wB = 127.228637455943, -14.4145009582752, 34.1200234466507, -3.1404203211843, 7.68, 2.32

    EA, EA_A, EA_B, shareA, shareB, closing = compute_ea_with_shares(
        xA, yA, vA, hA, lA, wA,
        xB, yB, vB, hB, lB, wB,
    )
    print(f"EA = {EA:.6f} m/s²")
    print(f"Shares A/B = ({shareA:.3f}, {shareB:.3f}), closing = {closing:.3f} m/s")
    print(f"EA apportioned -> A: {EA_A:.6f}, B: {EA_B:.6f}")

if __name__ == "__main__":
    main()
