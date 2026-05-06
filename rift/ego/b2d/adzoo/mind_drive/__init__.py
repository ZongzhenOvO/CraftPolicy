"""MindDrive plugin bootstrap (minimal, isolated from shared b2d mmcv)."""
from importlib import import_module
from typing import Sequence

__all__ = ['register_minddrive_plugin']


def _import_modules(modules: Sequence[str]):
    for module in modules:
        import_module(module, __name__)


def register_minddrive_plugin():
    modules = (
        '.minddrive_plugin.core.bbox.assigners.map_assigner',
        '.minddrive_plugin.datasets.pipelines',
        '.minddrive_plugin.models.detectors.minddrive',
        '.minddrive_plugin.models.backbones.eva_vit',
        '.minddrive_plugin.models.dense_heads.minddrive_head',
        '.minddrive_plugin.models.dense_heads.minddrive_head_map',
        '.minddrive_plugin.models.losses.map_loss',
    )
    _import_modules(modules)


# eagerly register on import
register_minddrive_plugin()
