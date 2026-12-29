"""Compatibility alias for src.res.model.lifecycle.hidden_provenance."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.lifecycle.hidden_provenance import (
        checkpoint as checkpoint,
        configured_sources as configured_sources,
        representation_version as representation_version,
        node_inputs as node_inputs,
        record_inputs as record_inputs,
        historical_changes as historical_changes,
        evaluation_inputs as evaluation_inputs,
        lock_inputs as lock_inputs,
        copy_inputs as copy_inputs,
    )

from src.res.model.lifecycle import hidden_provenance as _implementation

__all__ = ['checkpoint', 'configured_sources', 'representation_version', 'node_inputs', 'record_inputs', 'historical_changes', 'evaluation_inputs', 'lock_inputs', 'copy_inputs']

sys.modules[__name__] = _implementation
