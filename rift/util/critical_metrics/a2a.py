#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
Agent-to-agent critical metrics aggregation.
"""
from typing import List

import numpy as np

from rift.util.nuplan_state_utils import CarlaAgentState

from .act import compute_act
from .ea import compute_ea
from .helpers import ROUND_DIGITS, calculate_TDM_MFD, calculate_v_Br, safe_round

CRITICAL_RANGE = {
    "RTTC": (0.1, 3.0),
    "ACT": (0.1, 3.0),
    "EA": (1.5, 6.0),
    "MEI": (2.5, 12.0),
}

# Fallbacks for situations with no nearby agents or fully invalid metrics
SAFE_FALLBACK_LARGE = 10.0  # For metrics where smaller is more dangerous (RTTC, ACT)
SAFE_FALLBACK_ZERO = 0.0    # For metrics where larger is more dangerous (MEI, EA)
from .mei import compute_mei_bundle
from .rttc import compute_RTTC


def get_a2a_metrics(x_A, y_A, v_A, h_A, l_A, w_A,
                    x_B, y_B, v_B, h_B, l_B, w_B):
    """
    Compute real-time metrics for a pair of agents.
    Returns RTTC, ACT, MEI, EA.
    """
    v_Br = calculate_v_Br(x_A, y_A, v_A, h_A, x_B, y_B, v_B, h_B)

    RTTC_val = compute_RTTC(x_A, y_A, v_A, h_A, l_A, w_A,
                            x_B, y_B, v_B, h_B, l_B, w_B) if v_Br >= 0 else np.nan
    RTTC = np.nan if (RTTC_val is None or RTTC_val < 0) else safe_round(RTTC_val, ROUND_DIGITS)

    mei_bundle = compute_mei_bundle(
        x_A, y_A, v_A, h_A, l_A, w_A,
        x_B, y_B, v_B, h_B, l_B, w_B,
        rttc=RTTC_val if not np.isnan(RTTC_val) else None,
    )
    MEI = mei_bundle['MEI']

    if v_Br > 0 and not np.isnan(RTTC):
        TDM, InDepth, dis_shortest = calculate_TDM_MFD(
            x_A, y_A, v_A, h_A, l_A, w_A,
            x_B, y_B, v_B, h_B, l_B, w_B
        )
        TDM = np.nan if TDM is None or TDM < 0 else TDM
        InDepth = np.nan if InDepth is None else InDepth
        dis_shortest = np.nan if dis_shortest is None else dis_shortest
        ACT = compute_act(dis_shortest, v_Br)
    else:
        ACT = np.nan

    EA = compute_ea(
        x_A, y_A, v_A, h_A, l_A, w_A,
        x_B, y_B, v_B, h_B, l_B, w_B,
    ) if v_Br >= 0 else 0.0

    return {
        'RTTC': RTTC,
        'ACT': ACT,
        'MEI': MEI,
        'EA': EA,
    }


def _aggregate_critical_metrics(
    ego_state: CarlaAgentState,
    ego_nearby_agent_states: List[CarlaAgentState],
    selected_keys: set[str],
):
    """Aggregate pairwise metrics for ego vs. nearby agents for the requested keys."""
    if not ego_nearby_agent_states:
        return {
            m: SAFE_FALLBACK_ZERO if m in {'MEI', 'EA'} else SAFE_FALLBACK_LARGE
            for m in selected_keys
        }

    metrics_list = []
    for agent_state in ego_nearby_agent_states:
        v_Br = calculate_v_Br(
            ego_state.center.x, ego_state.center.y, ego_state.dynamic_car_state.speed, ego_state.center.heading,
            agent_state.center.x, agent_state.center.y, agent_state.dynamic_car_state.speed, agent_state.center.heading,
        )

        agent_metrics = {}
        rttc_val = None
        rttc = np.nan

        if selected_keys & {'RTTC', 'ACT', 'MEI'}:
            if v_Br >= 0:
                rttc_val = compute_RTTC(
                    ego_state.center.x, ego_state.center.y, ego_state.dynamic_car_state.speed, ego_state.center.heading,
                    ego_state.car_footprint.length, ego_state.car_footprint.width,
                    agent_state.center.x, agent_state.center.y, agent_state.dynamic_car_state.speed, agent_state.center.heading,
                    agent_state.car_footprint.length, agent_state.car_footprint.width,
                )
                rttc = np.nan if (rttc_val is None or rttc_val < 0) else safe_round(rttc_val, ROUND_DIGITS)
            else:
                rttc_val = None
                rttc = np.nan

            if 'RTTC' in selected_keys:
                agent_metrics['RTTC'] = rttc

        if 'MEI' in selected_keys:
            mei_bundle = compute_mei_bundle(
                ego_state.center.x, ego_state.center.y, ego_state.dynamic_car_state.speed, ego_state.center.heading,
                ego_state.car_footprint.length, ego_state.car_footprint.width,
                agent_state.center.x, agent_state.center.y, agent_state.dynamic_car_state.speed, agent_state.center.heading,
                agent_state.car_footprint.length, agent_state.car_footprint.width,
                rttc=rttc_val if rttc_val is not None else None,
            )
            agent_metrics['MEI'] = mei_bundle['MEI']

        if 'ACT' in selected_keys:
            if v_Br > 0 and not np.isnan(rttc):
                TDM, InDepth, dis_shortest = calculate_TDM_MFD(
                    ego_state.center.x, ego_state.center.y, ego_state.dynamic_car_state.speed, ego_state.center.heading,
                    ego_state.car_footprint.length, ego_state.car_footprint.width,
                    agent_state.center.x, agent_state.center.y, agent_state.dynamic_car_state.speed, agent_state.center.heading,
                    agent_state.car_footprint.length, agent_state.car_footprint.width,
                )
                dis_shortest = np.nan if dis_shortest is None else dis_shortest
                agent_metrics['ACT'] = compute_act(dis_shortest, v_Br)
            else:
                agent_metrics['ACT'] = np.nan

        if 'EA' in selected_keys:
            agent_metrics['EA'] = compute_ea(
                ego_state.center.x, ego_state.center.y, ego_state.dynamic_car_state.speed, ego_state.center.heading,
                ego_state.car_footprint.length, ego_state.car_footprint.width,
                agent_state.center.x, agent_state.center.y, agent_state.dynamic_car_state.speed, agent_state.center.heading,
                agent_state.car_footprint.length, agent_state.car_footprint.width,
            ) if v_Br >= 0 else 0.0

        metrics_list.append(agent_metrics)

    aggregated_metrics = {}
    for k in selected_keys:
        values = np.array([m.get(k, np.nan) for m in metrics_list])
        if np.all(np.isnan(values)):
            aggregated_metrics[k] = SAFE_FALLBACK_ZERO if k in {'MEI', 'EA'} else SAFE_FALLBACK_LARGE
        else:
            aggregated_metrics[k] = np.nanmax(values) if k in {'MEI', 'EA'} else np.nanmin(values)

    return aggregated_metrics


def get_all_critical_metrics(
    ego_state: CarlaAgentState,
    ego_nearby_agent_states: List[CarlaAgentState],
):
    """Aggregate RTTC, ACT, MEI, EA across nearby agents and return all results."""
    return _aggregate_critical_metrics(ego_state, ego_nearby_agent_states, {'RTTC', 'ACT', 'MEI', 'EA'})


def get_critical_metric(
    ego_state: CarlaAgentState,
    ego_nearby_agent_states: List[CarlaAgentState],
    metric_name: str,
):
    """
    Aggregate pairwise metrics for ego vs. nearby agents and return a single metric.

    metric_name should be one of RTTC, ACT, MEI, EA (case-insensitive).

    Aggregation rules:
    - RTTC, ACT: minimum across nearby agents.
    - MEI, EA: maximum across nearby agents.
    """
    if not metric_name:
        raise ValueError("metric_name is required; choose from {'RTTC', 'ACT', 'MEI', 'EA'}.")

    key = metric_name.upper()
    valid_keys = {'RTTC', 'ACT', 'MEI', 'EA'}
    if key not in valid_keys:
        raise ValueError(f"Unsupported metric_name '{metric_name}'. Choose from {sorted(valid_keys)}.")

    aggregated = _aggregate_critical_metrics(ego_state, ego_nearby_agent_states, {key})
    return aggregated[key]


def get_normed_critical_metric(
    ego_state: CarlaAgentState,
    ego_nearby_agent_states: List[CarlaAgentState],
    metric_name: str,
):
    """
    Aggregate pairwise metrics for ego vs. nearby agents and return a single metric.

    metric_name should be one of RTTC, ACT, MEI, EA (case-insensitive).

    Aggregation rules:
    - RTTC, ACT: minimum across nearby agents.
    - MEI, EA: maximum across nearby agents.
    """
    if not metric_name:
        raise ValueError("metric_name is required; choose from {'RTTC', 'ACT', 'MEI', 'EA'}.")

    key = metric_name.upper()
    valid_keys = {'RTTC', 'ACT', 'MEI', 'EA'}
    if key not in valid_keys:
        raise ValueError(f"Unsupported metric_name '{metric_name}'. Choose from {sorted(valid_keys)}.")

    aggregated = _aggregate_critical_metrics(ego_state, ego_nearby_agent_states, {key})
    metric = aggregated[key]
    min_val, max_val = CRITICAL_RANGE[key]

    if key in {'RTTC', 'ACT'}:
        # smaller is more dangerous
        normed_value = (max_val - metric) / (max_val - min_val)
    else:
        # larger is more dangerous
        normed_value = (metric - min_val) / (max_val - min_val)

    normed_value = np.clip(normed_value, 0.0, 1.0)

    return normed_value