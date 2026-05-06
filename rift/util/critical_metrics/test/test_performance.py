#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Lightweight performance smoke tests to guard against regressions.
Thresholds are generous to remain stable across machines.
"""
import time
import numpy as np

from rift.util.critical_metrics.a2a import get_a2a_metrics


def _random_params(n=256, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-50, 50, size=n)
    y = rng.uniform(-50, 50, size=n)
    v = rng.uniform(0, 15, size=n)
    h = rng.uniform(-np.pi, np.pi, size=n)
    l = rng.uniform(4.0, 5.0, size=n)
    w = rng.uniform(1.7, 2.2, size=n)
    return x, y, v, h, l, w


def test_batch_get_a2a_metrics_speed():
    """
    Run many get_a2a_metrics calls and ensure the runtime stays within a lax bound.
    This is a smoke test, not a strict benchmark.
    """
    n = 256
    xA, yA, vA, hA, lA, wA = _random_params(n=n, seed=1)
    xB, yB, vB, hB, lB, wB = _random_params(n=n, seed=2)

    start = time.perf_counter()
    for i in range(n):
        get_a2a_metrics(
            xA[i], yA[i], vA[i], hA[i], lA[i], wA[i],
            xB[i], yB[i], vB[i], hB[i], lB[i], wB[i],
        )
    duration = time.perf_counter() - start

    # Generous threshold: ~256 calls should comfortably finish well below this on modest hardware.
    assert duration < 0.8
