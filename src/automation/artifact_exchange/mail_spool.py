"""Forward late imports from pre-upgrade workers to src.ops.artifact_exchange.mail_spool."""
from __future__ import annotations

from importlib import import_module
import sys

__all__ = []

sys.modules[__name__] = import_module('src.ops.artifact_exchange.mail_spool')
