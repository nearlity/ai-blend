"""A bounded, addon-owned diagnostic log; no images or credentials."""

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path

_logger = logging.getLogger("image_scene_builder")
_logger.setLevel(logging.INFO)
_logger.propagate = False


def log_path():
    from .runtime.data_paths import subdirectory
    return subdirectory('logs', create=False) / 'plugin.log'


def logger():
    if not _logger.handlers:
        try:
            path = log_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(path, maxBytes=1048576, backupCount=2, encoding="utf-8")
        except OSError:
            handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        _logger.addHandler(handler)
    return _logger


def close():
    for handler in list(_logger.handlers):
        handler.close()
        _logger.removeHandler(handler)
