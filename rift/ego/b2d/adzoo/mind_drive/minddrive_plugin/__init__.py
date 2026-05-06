"""MindDrive-specific mmcv extensions (slimmed).

Importing this package registers only the custom components MindDrive needs,
while relying on the shared b2d/mmcv for everything else.
"""
from importlib import import_module
from typing import Sequence

__all__ = ['register_plugin']


def _import_modules(modules: Sequence[str]):
	for module in modules:
		import_module(module, __name__)


def register_plugin():
	modules = (
		'.core.bbox.assigners.map_assigner',
		'.datasets.pipelines',
		'.models.backbones.eva_vit',
		'.models.detectors.minddrive',
		'.models.dense_heads.minddrive_head',
		'.models.dense_heads.minddrive_head_map',
		'.models.losses.map_loss',
	)
	_import_modules(modules)


register_plugin()
