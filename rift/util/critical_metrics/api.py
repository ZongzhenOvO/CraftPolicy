#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
Authoritative public interface for critical metric computations.
All other helpers remain available via their submodules if needed internally.
"""
from .a2a import get_critical_metric, get_all_critical_metrics, get_normed_critical_metric

__all__ = ['get_critical_metric', 'get_all_critical_metrics', 'get_normed_critical_metric']
