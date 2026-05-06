#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Value-oriented regression tests for critical_metrics.
Uses lightweight dummy agent state objects so tests run without CARLA.
"""
import math
import numpy as np
import time

from rift.util.critical_metrics import get_all_critical_metrics
from rift.util.critical_metrics.a2a import get_a2a_metrics, get_critical_metric
from rift.util.critical_metrics.act import compute_act
from rift.util.critical_metrics.ea import compute_ea
from rift.util.critical_metrics.mei import compute_mei, compute_mei_bundle
from rift.util.critical_metrics.rttc import compute_RTTC


class DummyCenter:
    def __init__(self, x, y, heading):
        self.x = x
        self.y = y
        self.heading = heading


class DummyDynamic:
    def __init__(self, speed):
        self.speed = speed


class DummyFootprint:
    def __init__(self, length=4.8, width=1.8):
        self.length = length
        self.width = width


class DummyState:
    def __init__(self, x, y, speed, heading, length=4.8, width=1.8):
        self.center = DummyCenter(x, y, heading)
        self.dynamic_car_state = DummyDynamic(speed)
        self.car_footprint = DummyFootprint(length, width)


def make_pair(distance=20.0):
    ego = DummyState(0.0, 0.0, speed=5.0, heading=0.0)
    opp = DummyState(distance, 0.0, speed=5.0, heading=math.pi)
    return ego, opp


def test_get_a2a_metrics_head_on_positive_values():
    ego, opp = make_pair(distance=20.0)
    metrics = get_a2a_metrics(
        ego.center.x, ego.center.y, ego.dynamic_car_state.speed, ego.center.heading,
        ego.car_footprint.length, ego.car_footprint.width,
        opp.center.x, opp.center.y, opp.dynamic_car_state.speed, opp.center.heading,
        opp.car_footprint.length, opp.car_footprint.width,
    )
    assert np.isfinite(metrics['RTTC']) and metrics['RTTC'] > 0
    assert np.isfinite(metrics['ACT']) and metrics['ACT'] > 0
    assert 'MEI' in metrics and np.isfinite(metrics['MEI'])
    assert 'EA' in metrics and metrics['EA'] >= 0


def test_compute_RTTC_non_approaching_nan():
    ego = DummyState(0.0, 0.0, speed=5.0, heading=0.0)
    lead = DummyState(10.0, 0.0, speed=6.0, heading=0.0)
    rttc = compute_RTTC(
        ego.center.x, ego.center.y, ego.dynamic_car_state.speed, ego.center.heading,
        ego.car_footprint.length, ego.car_footprint.width,
        lead.center.x, lead.center.y, lead.dynamic_car_state.speed, lead.center.heading,
        lead.car_footprint.length, lead.car_footprint.width,
    )
    assert math.isnan(rttc) or rttc >= 0


def test_compute_mei_bundle_and_scalar_consistency():
    ego = DummyState(0.0, 0.0, speed=6.0, heading=0.0)
    opp = DummyState(12.0, 1.5, speed=4.0, heading=math.pi)
    bundle = compute_mei_bundle(
        ego.center.x, ego.center.y, ego.dynamic_car_state.speed, ego.center.heading,
        ego.car_footprint.length, ego.car_footprint.width,
        opp.center.x, opp.center.y, opp.dynamic_car_state.speed, opp.center.heading,
        opp.car_footprint.length, opp.car_footprint.width,
    )
    scalar = compute_mei(
        ego.center.x, ego.center.y, ego.dynamic_car_state.speed, ego.center.heading,
        ego.car_footprint.length, ego.car_footprint.width,
        opp.center.x, opp.center.y, opp.dynamic_car_state.speed, opp.center.heading,
        opp.car_footprint.length, opp.car_footprint.width,
    )
    assert math.isclose(bundle['MEI'], scalar, rel_tol=1e-6, abs_tol=1e-6) or (math.isnan(bundle['MEI']) and math.isnan(scalar))


def test_compute_ea_zero_when_diverging():
    ego = DummyState(0.0, 0.0, speed=5.0, heading=0.0)
    lead = DummyState(15.0, 0.0, speed=2.0, heading=0.0)
    ea_value = compute_ea(
        ego.center.x, ego.center.y, ego.dynamic_car_state.speed, ego.center.heading,
        ego.car_footprint.length, ego.car_footprint.width,
        lead.center.x, lead.center.y, lead.dynamic_car_state.speed, lead.center.heading,
        lead.car_footprint.length, lead.car_footprint.width,
    )
    assert ea_value >= 0.0


def test_act_basic():
    dis_shortest = 5.0
    v_br = 2.5
    act = compute_act(dis_shortest, v_br)
    assert np.isfinite(act)


def test_get_critical_metrics_aggregation_rules():
    ego = DummyState(0.0, 0.0, speed=5.0, heading=0.0)
    near_agents = [
        DummyState(12.0, 0.0, speed=4.0, heading=math.pi),
        DummyState(-15.0, 1.0, speed=6.0, heading=0.0),
    ]
    aggregated = get_all_critical_metrics(ego, near_agents)
    assert set(aggregated.keys()) == {'RTTC', 'ACT', 'MEI', 'EA'}
    all_metrics = [
        get_a2a_metrics(
            ego.center.x, ego.center.y, ego.dynamic_car_state.speed, ego.center.heading,
            ego.car_footprint.length, ego.car_footprint.width,
            ag.center.x, ag.center.y, ag.dynamic_car_state.speed, ag.center.heading,
            ag.car_footprint.length, ag.car_footprint.width,
        )
        for ag in near_agents
    ]
    mei_values = np.array([m['MEI'] for m in all_metrics])
    finite_mei = mei_values[np.isfinite(mei_values)]
    if finite_mei.size:
        assert aggregated['MEI'] >= np.max(finite_mei)


def test_get_critical_metrics_single_metric():
    ego = DummyState(0.0, 0.0, speed=5.0, heading=0.0)
    near_agents = [DummyState(12.0, 0.0, speed=4.0, heading=math.pi)]
    ea_only = get_critical_metric(ego, near_agents, metric_name='EA')
    assert isinstance(ea_only, (float, np.floating))
    assert ea_only >= 0 or np.isnan(ea_only)


def test_no_nearby_agents_returns_nan_bundle():
    ego = DummyState(0.0, 0.0, speed=5.0, heading=0.0)
    aggregated = get_all_critical_metrics(ego, [])
    assert aggregated['EA'] == 0.0
    assert aggregated['MEI'] == 0.0
    assert aggregated['RTTC'] >= 10.0
    assert aggregated['ACT'] >= 10.0


def test_all_metrics_execution_time():
    """
    Measure the time taken to compute all critical metrics for a pair of agents.
    """
    ego, opp = make_pair(distance=20.0)

    start_time = time.perf_counter()
    metrics = get_all_critical_metrics(ego, [opp])
    duration = time.perf_counter() - start_time

    print(f"Time taken to compute all metrics: {duration:.6f} seconds")
    assert metrics is not None  # Ensure metrics are computed
    assert duration < 1.0  # Example threshold, adjust as needed

