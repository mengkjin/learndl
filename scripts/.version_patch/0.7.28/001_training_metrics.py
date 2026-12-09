# coding: utf-8
# description: Reorganize training metrics and deduplicate model manifests.
# content: Move full metrics, backfill epoch summaries and preserve model approval checksums.
# email: False
# mode: os

"""Migrate model metrics and node provenance in a single version patch."""
from __future__ import annotations

from src.automation.version_patch import Context, load_patch_support

__all__ = ['apply', 'verify']

_metrics = load_patch_support('0.7.28', 'training_metrics')
_manifests = load_patch_support('0.7.28', 'compact_model_manifests')


def apply(ctx: Context) -> None:
    _manifests.apply(ctx)
    _metrics.apply(ctx)


def verify(ctx: Context) -> bool:
    return _manifests.verify(ctx) and _metrics.verify(ctx)
