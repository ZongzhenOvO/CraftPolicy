#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Utility helpers for manipulating MMCV config objects."""
from __future__ import annotations

from typing import Any


def override_cfg(cfg, overrides: dict[str, Any]):
    """Override nested keys inside a MMCV Config object.

    Keys follow dot-separated notation (e.g. ``model.head.linear.bias``).
    Missing intermediate keys raise ``KeyError`` to surface invalid overrides.
    """
    if not overrides:
        return cfg

    for key, value in overrides.items():
        parts = key.split('.')
        obj = cfg
        for part in parts[:-1]:
            if part not in obj:
                raise KeyError(f"Key '{part}' not found while overriding '{key}'.")
            obj = obj[part]
        obj[parts[-1]] = value
    return cfg
