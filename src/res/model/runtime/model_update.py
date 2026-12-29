"""Compatibility alias for src.res.model.workflow.model_update."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.workflow.model_update import (
        ModelUpdate as ModelUpdate,
        scan_model_updates as scan_model_updates,
        advance_model_update as advance_model_update,
        automatic_model_eligible as automatic_model_eligible,
        automatic_model_policy as automatic_model_policy,
        model_update_session as model_update_session,
        update_paused as update_paused,
    )

from src.res.model.workflow import model_update as _implementation

__all__ = ['ModelUpdate', 'scan_model_updates', 'advance_model_update', 'automatic_model_eligible', 'automatic_model_policy', 'model_update_session', 'update_paused']

sys.modules[__name__] = _implementation
