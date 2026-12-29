"""Compatibility alias for src.res.model.evaluation.report_saving."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.report_saving import (
        save_report as save_report,
        save_report_snapshot as save_report_snapshot,
    )

from src.res.model.evaluation import report_saving as _implementation

__all__ = ['save_report', 'save_report_snapshot']

sys.modules[__name__] = _implementation
