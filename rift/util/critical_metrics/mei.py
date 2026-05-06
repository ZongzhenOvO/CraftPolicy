#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
Minimal Evasive Index (MEI) computation integrated with the existing
critical_metrics helpers. This wraps the original logic but leans on
shared utilities to avoid duplicated geometry code.
"""
import math
import numpy as np

from .helpers import ROUND_DIGITS, safe_round
from .rttc import compute_RTTC
from .ea import check_collisions, compute_indepth, compute_min_distance

__all__ = ['compute_mei', 'compute_mei_bundle']


def _as_bool(value) -> bool:
    """Safely collapse numpy booleans/arrays to a Python bool."""
    if isinstance(value, np.ndarray):
        return bool(np.any(value))
    return bool(value)


def _compute_mei_core(x_A, y_A, v_A, h_A, l_A, w_A,
                      x_B, y_B, v_B, h_B, l_B, w_B,
                      rttc: float | None = None):
    """
    Core MEI computation that follows the original gating rules:
    - Skip if already colliding.
    - Skip if closest approach speed is non-positive.
    - Skip if InDepth is negative.
    - Skip if RTTC is invalid or non-positive.
    Returns (mei, shortest_distance, v_closest, indepth).
    """
    if _as_bool(check_collisions(x_A, y_A, x_B, y_B, h_A, h_B, l_A, w_A, l_B, w_B)):
        return np.nan, np.nan, np.nan, np.nan

    shortest_distance, _, v_closest = compute_min_distance(
        x_A, y_A, v_A, h_A, l_A, w_A,
        x_B, y_B, v_B, h_B, l_B, w_B,
    )
    if v_closest <= 0 or np.isnan(v_closest):
        return np.nan, shortest_distance, v_closest, np.nan

    indepth = compute_indepth(x_A, y_A, v_A, h_A, l_A, w_A, x_B, y_B, v_B, h_B, l_B, w_B)
    if indepth is None or indepth < 0:
        return np.nan, shortest_distance, v_closest, indepth

    rttc_val = compute_RTTC(
        x_A, y_A, v_A, h_A, l_A, w_A,
        x_B, y_B, v_B, h_B, l_B, w_B,
    ) if rttc is None else rttc

    if rttc_val is None or np.isnan(rttc_val) or rttc_val <= 0:
        return np.nan, shortest_distance, v_closest, indepth

    mei = safe_round(indepth / rttc_val, ROUND_DIGITS)
    return mei, shortest_distance, v_closest, indepth


def compute_mei_bundle(x_A, y_A, v_A, h_A, l_A, w_A,
                       x_B, y_B, v_B, h_B, l_B, w_B,
                       rttc: float | None = None):
    """
    Compute MEI and return a rich bundle with intermediate values for debugging
    and visualization. RTTC can be provided to avoid recomputation.
    """
    mei, shortest_distance, v_closest, indepth = _compute_mei_core(
        x_A, y_A, v_A, h_A, l_A, w_A,
        x_B, y_B, v_B, h_B, l_B, w_B,
        rttc=rttc,
    )
    act_closest = safe_round(shortest_distance / v_closest, ROUND_DIGITS) if v_closest and v_closest > 0 else np.nan
    return {
        'MEI': mei,
        'MEI_InDepth': indepth,
        'MEI_v_closest': v_closest,
        'MEI_distance': shortest_distance,
        'MEI_ACT': act_closest,
        'MEI_RTTC': rttc if rttc is not None else np.nan,
    }


def compute_mei(*args, **kwargs):
    """Convenience wrapper that returns only the MEI scalar."""
    return compute_mei_bundle(*args, **kwargs)['MEI']


if __name__ == '__main__':
    # Simple manual check
    value = compute_mei(0, 0, 5, 0, 4.8, 1.8, 20, 0, 5, math.pi, 4.8, 1.8)
    print(f"MEI = {value:.3f}")
