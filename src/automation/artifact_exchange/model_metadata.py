"""Compatibility import for src.ops.artifact_exchange.model_metadata."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.artifact_exchange.model_metadata import BACKFILL_TASK as BACKFILL_TASK
    from src.ops.artifact_exchange.model_metadata import DIRECTORIES as DIRECTORIES
    from src.ops.artifact_exchange.model_metadata import canonical_member as canonical_member
    from src.ops.artifact_exchange.model_metadata import metadata_baseline as metadata_baseline
    from src.ops.artifact_exchange.model_metadata import metadata_specs as metadata_specs
    from src.ops.artifact_exchange.model_metadata import migrate_model_html as migrate_model_html
    from src.ops.artifact_exchange.model_metadata import received_capture_path as received_capture_path

__all__ = []

sys.modules[__name__] = import_module('src.ops.artifact_exchange.model_metadata')
