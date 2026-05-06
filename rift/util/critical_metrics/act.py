#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
Actual collision time calculations.
"""
import numpy as np

from .helpers import ROUND_DIGITS, safe_round


def compute_act(dis_shortest, v_br):
    """
    Compute ACT as the shortest distance divided by the relative approaching speed.
    Returns NaN when inputs are invalid or vehicles are not approaching.
    """
    if dis_shortest is None or np.isnan(dis_shortest) or v_br <= 0:
        return np.nan
    value = dis_shortest / v_br
    if value < 0:
        return np.nan
    return safe_round(value, ROUND_DIGITS)
