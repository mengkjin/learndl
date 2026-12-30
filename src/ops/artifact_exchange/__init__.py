"""Opt-in research artifact exchange. Load the publisher and receiver independently."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.shared.artifact_config import Config as Config
    from .core import ArtifactSpec as ArtifactSpec, publish_artifacts as publish_artifacts
    from .receiver import receive as receive

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.core': ('ArtifactSpec', 'publish_artifacts'),
    'src.shared.artifact_config': ('Config',),
    '.receiver': ('receive',),
})
