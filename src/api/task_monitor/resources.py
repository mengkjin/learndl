"""Compatibility import for the shared host resource sampler."""
from __future__ import annotations

import sys

from src.shared.resource import host as _implementation
from src.shared.resource.host import GPUUsage, ResourceSnapshot, sample_resources

__all__ = ['GPUUsage', 'ResourceSnapshot', 'sample_resources']

sys.modules[__name__] = _implementation
