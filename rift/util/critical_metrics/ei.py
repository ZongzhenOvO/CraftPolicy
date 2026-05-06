#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
Evaluation index calculations.
"""
import numpy as np

from .helpers import ROUND_DIGITS, safe_round


def compute_ei_v1(in_depth, tdm):
    """
    Compute EI using InDepth / TDM.
    Returns NaN when inputs are invalid or TDM is zero.
    """
    if tdm is None or np.isnan(tdm) or tdm == 0:
        return np.nan
    return safe_round(in_depth / tdm, ROUND_DIGITS)


def compute_ei_v2(in_depth, rttc):
    """
    Compute EI using InDepth / RTTC.
    Returns NaN when inputs are invalid or RTTC is zero.
    """
    if rttc is None or np.isnan(rttc) or rttc == 0:
        return np.nan
    return safe_round(in_depth / rttc, ROUND_DIGITS)
