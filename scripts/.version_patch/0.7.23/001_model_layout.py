# coding: utf-8
# description: Organize existing model metadata and captured execution logs.
# content: Inventory and back up selected files, preserve build identities and receiver ordering.
# email: False
# mode: os

"""Move model metadata and confirmed execution captures without rebuilding any model."""
from __future__ import annotations

from src.automation.version_patch import load_patch_support

__all__ = ['apply', 'verify']

_layout = load_patch_support('0.7.23', 'model_layout')
apply = _layout.apply
verify = _layout.verify
