#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File    : __init__.py
@Date    : 2024/7/7
"""
from rift.util.lazy_registry import LazyClassRegistry


CBV_RECOGNITION_LIST = LazyClassRegistry({
    'attention': 'rift.cbv.recognition.attention_based.attn_cbv.AttnCBVRecog',
    'rule': 'rift.cbv.recognition.rule_based.rule_cbv.RuleCBVRecog',
})