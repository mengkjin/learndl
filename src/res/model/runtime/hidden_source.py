"""Compatibility alias for src.res.model.lifecycle.hidden_source."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.lifecycle.hidden_source import (
        HiddenSource as HiddenSource,
        HiddenSourceError as HiddenSourceError,
        HiddenSourceIssue as HiddenSourceIssue,
        hidden_source_path as hidden_source_path,
        check_retired as check_retired,
        resolve_hidden_sources as resolve_hidden_sources,
        persist_hidden_sources as persist_hidden_sources,
        hold_hidden_sources as hold_hidden_sources,
        inspect_hidden_sources as inspect_hidden_sources,
        adopt_hidden_sources as adopt_hidden_sources,
        retire_hidden_build as retire_hidden_build,
        Binding as Binding,
    )

from src.res.model.lifecycle import hidden_source as _implementation

__all__ = ['HiddenSource', 'HiddenSourceError', 'HiddenSourceIssue', 'hidden_source_path', 'check_retired', 'resolve_hidden_sources', 'persist_hidden_sources', 'hold_hidden_sources', 'inspect_hidden_sources', 'adopt_hidden_sources', 'retire_hidden_build', 'Binding']

sys.modules[__name__] = _implementation
