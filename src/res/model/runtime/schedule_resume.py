"""Compatibility alias for src.res.model.lifecycle.schedule_resume."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.lifecycle.schedule_resume import (
        find_schedule_runs as find_schedule_runs,
        select_schedule_run as select_schedule_run,
        validate_saved_configs as validate_saved_configs,
        training_definition as training_definition,
        automatic_schedule_config as automatic_schedule_config,
        pinned_schedule_run as pinned_schedule_run,
    )

from src.res.model.lifecycle import schedule_resume as _implementation

__all__ = ['find_schedule_runs', 'select_schedule_run', 'validate_saved_configs', 'training_definition', 'automatic_schedule_config', 'pinned_schedule_run']

sys.modules[__name__] = _implementation
