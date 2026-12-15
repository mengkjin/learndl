"""Compatibility import for src.ops.artifact_exchange.model_builds."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.artifact_exchange.model_builds import ALIAS as ALIAS
    from src.ops.artifact_exchange.model_builds import INDEX as INDEX
    from src.ops.artifact_exchange.model_builds import METRICS_BACKFILL_TASK as METRICS_BACKFILL_TASK
    from src.ops.artifact_exchange.model_builds import PENDING as PENDING
    from src.ops.artifact_exchange.model_builds import apply_update as apply_update
    from src.ops.artifact_exchange.model_builds import archived_builds as archived_builds
    from src.ops.artifact_exchange.model_builds import legacy_member as legacy_member
    from src.ops.artifact_exchange.model_builds import legacy_target as legacy_target
    from src.ops.artifact_exchange.model_builds import load as load
    from src.ops.artifact_exchange.model_builds import merge_legacy_log as merge_legacy_log
    from src.ops.artifact_exchange.model_builds import replace_file as replace_file

__all__ = []

sys.modules[__name__] = import_module('src.ops.artifact_exchange.model_builds')
