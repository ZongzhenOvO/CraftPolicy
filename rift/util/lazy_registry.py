#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Lazy registry that defers imports until a class is first requested.
"""

from importlib import import_module
from typing import Dict, Iterator, Mapping


class LazyClassRegistry(Mapping[str, type]):
    def __init__(self, path_map: Dict[str, str]):
        self._path_map = dict(path_map)
        self._cache: Dict[str, type] = {}

    def _resolve(self, name: str) -> type:
        module_name, attr = self._path_map[name].rsplit('.', 1)
        module = import_module(module_name)
        cls = getattr(module, attr)
        self._cache[name] = cls
        return cls

    def __getitem__(self, name: str) -> type:
        if name not in self._path_map:
            raise KeyError(f"Unknown registry key: {name}")
        if name in self._cache:
            return self._cache[name]
        return self._resolve(name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._path_map)

    def __len__(self) -> int:
        return len(self._path_map)

    def keys(self):
        return self._path_map.keys()

    def values(self):
        return [self[name] for name in self._path_map]

    def items(self):
        return [(name, self[name]) for name in self._path_map]

    def available(self):
        return tuple(self._path_map.keys())
