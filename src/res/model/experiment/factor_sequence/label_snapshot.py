"""Compatibility alias for src.res.model.data.label_snapshot."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.data.label_snapshot import (
        LABEL as LABEL,
        read_live_labels as read_live_labels,
        label_digest as label_digest,
        current_label_snapshot as current_label_snapshot,
        load_label_snapshot as load_label_snapshot,
        load_evaluation_snapshot as load_evaluation_snapshot,
    )

from src.res.model.data import label_snapshot as _implementation

__all__ = ['LABEL', 'read_live_labels', 'label_digest', 'current_label_snapshot', 'load_label_snapshot', 'load_evaluation_snapshot']

sys.modules[__name__] = _implementation
