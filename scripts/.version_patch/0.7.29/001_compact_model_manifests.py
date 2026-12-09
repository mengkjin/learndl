# coding: utf-8
# description: Deduplicate effective model configurations in existing manifests.
# content: Back up original registries and preserve the checksums of approved model nodes.
# email: False
# mode: os

"""Run the model manifest compaction patch."""
from __future__ import annotations

from src.automation.version_patch import load_patch_support

__all__ = ['apply', 'verify']

_manifest_patch = load_patch_support('0.7.29', 'compact_model_manifests')
apply = _manifest_patch.apply
verify = _manifest_patch.verify
