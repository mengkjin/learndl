"""Compatibility access to src.ops.artifact_exchange."""
from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

_target = import_module('src.ops.artifact_exchange')
if TYPE_CHECKING:
    from src.ops.artifact_exchange import (
        ArtifactSpec as ArtifactSpec, Config as Config, publish_artifacts as publish_artifacts,
        receive as receive,
    )

__all__ = ['ArtifactSpec', 'Config', 'publish_artifacts', 'receive']


def __getattr__(name: str):
    return getattr(_target, name)


def __dir__():
    return dir(_target)
