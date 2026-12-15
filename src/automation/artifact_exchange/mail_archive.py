"""Compatibility import for src.ops.artifact_exchange.mail_archive."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.artifact_exchange.mail_archive import DEFAULT_TASKS as DEFAULT_TASKS
    from src.ops.artifact_exchange.mail_archive import publish_archive as publish_archive

__all__ = []

sys.modules[__name__] = import_module('src.ops.artifact_exchange.mail_archive')
