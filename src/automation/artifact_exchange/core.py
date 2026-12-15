"""Compatibility import for src.ops.artifact_exchange.core."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING
import sys

if TYPE_CHECKING:
    from src.ops.artifact_exchange.core import ArtifactSpec as ArtifactSpec
    from src.ops.artifact_exchange.core import Config as Config
    from src.ops.artifact_exchange.core import _file_lock as _file_lock
    from src.ops.artifact_exchange.core import _target as _target
    from src.ops.artifact_exchange.core import archive_target as archive_target
    from src.ops.artifact_exchange.core import archived_batches as archived_batches
    from src.ops.artifact_exchange.core import atomic_json as atomic_json
    from src.ops.artifact_exchange.core import category_root as category_root
    from src.ops.artifact_exchange.core import component as component
    from src.ops.artifact_exchange.core import digest as digest
    from src.ops.artifact_exchange.core import experiment_members as experiment_members
    from src.ops.artifact_exchange.core import fsync_dir as fsync_dir
    from src.ops.artifact_exchange.core import locked as locked
    from src.ops.artifact_exchange.core import publish_artifacts as publish_artifacts
    from src.ops.artifact_exchange.core import real_tree as real_tree
    from src.ops.artifact_exchange.core import received_member as received_member
    from src.ops.artifact_exchange.core import safe_path as safe_path
    from src.ops.artifact_exchange.core import sandboxed as sandboxed
    from src.ops.artifact_exchange.core import send_prepared as send_prepared

__all__ = []

sys.modules[__name__] = import_module('src.ops.artifact_exchange.core')
