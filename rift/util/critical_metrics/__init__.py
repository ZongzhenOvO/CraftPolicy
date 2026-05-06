#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
Public interface for critical metric computations.
Other helpers live in submodules (rttc, act, ea, mei, etc.).
"""
from .api import get_critical_metric, get_all_critical_metrics, get_normed_critical_metric

__all__ = ['get_critical_metric', 'get_all_critical_metrics', 'get_normed_critical_metric']
