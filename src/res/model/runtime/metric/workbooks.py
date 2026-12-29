"""Compatibility alias for src.res.model.evaluation.metric.workbooks."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.metric.workbooks import (
        EPOCH_KEYS as EPOCH_KEYS,
        DATASETS as DATASETS,
        epoch_sheet as epoch_sheet,
        with_batch_steps as with_batch_steps,
        legacy_batch_steps as legacy_batch_steps,
        write_summary as write_summary,
        metric_workbooks as metric_workbooks,
        read_epoch_totals as read_epoch_totals,
    )

from src.res.model.evaluation.metric import workbooks as _implementation

__all__ = ['EPOCH_KEYS', 'DATASETS', 'epoch_sheet', 'with_batch_steps', 'legacy_batch_steps', 'write_summary', 'metric_workbooks', 'read_epoch_totals']

sys.modules[__name__] = _implementation
