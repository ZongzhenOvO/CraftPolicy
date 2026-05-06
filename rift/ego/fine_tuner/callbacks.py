#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""Lightning callbacks shared by fine-tuners."""

from __future__ import annotations

from datetime import datetime
import logging
import time
from typing import TYPE_CHECKING

from lightning.pytorch.callbacks import Callback

if TYPE_CHECKING:  # pragma: no cover
    from rift.util.logger import Logger


class BufferPreprocessCallback(Callback):
    """Runs datamodule.preprocess_buffer() after Lightning attaches devices."""

    def __init__(self, metric_suffix: str = "preprocess_buffer_seconds") -> None:
        super().__init__()
        self._logger = logging.getLogger(__name__)
        self._metric_suffix = metric_suffix

    def _log_console(self, pl_module, message: str) -> None:
        print_fn = getattr(pl_module, "print", None)
        if callable(print_fn):
            print_fn(message)
        else:
            self._logger.info(message)

    def _log_metric(self, trainer, module_name: str, value: float) -> None:
        logger = getattr(trainer, "logger", None)
        if logger is None:
            return
        metric_name = f"{module_name}/{self._metric_suffix}"
        try:
            step = getattr(trainer, "global_step", 0) or 0
            logger.log_metrics({metric_name: value}, step=step)
        except Exception as exc:  # pragma: no cover - safety net
            self._logger.debug("Failed to push preprocess metric to logger: %s", exc)

    def on_fit_start(self, trainer, pl_module) -> None:  # type: ignore[override]
        datamodule = getattr(trainer, "datamodule", None)
        preprocess_fn = getattr(datamodule, "preprocess_buffer", None)
        if not callable(preprocess_fn):
            return

        model = getattr(pl_module, "model", pl_module)
        module_name = type(datamodule).__name__ if datamodule else "UnknownDataModule"

        start = time.perf_counter()
        preprocess_fn(model)
        elapsed = time.perf_counter() - start

        message = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {module_name} preprocess_buffer finished in {elapsed:.2f}s"
        self._log_console(pl_module, message)
        self._log_metric(trainer, module_name, elapsed)
