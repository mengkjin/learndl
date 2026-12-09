# coding: utf-8
# description: Backfill compact training metrics and publish them by model build.
# content: Retain full metrics and reconstruct epoch batch counts from saved workbooks.
# email: False
# mode: os

"""Run the versioned training metrics backfill."""
from __future__ import annotations

from src.automation.version_patch import load_patch_support

__all__ = ['apply', 'verify']

_metrics = load_patch_support('0.7.28', 'training_metrics')
apply = _metrics.apply
verify = _metrics.verify
