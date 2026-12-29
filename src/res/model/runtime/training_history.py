"""Compatibility alias for src.res.model.lifecycle.training_history."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.lifecycle.training_history import (
        TrainingRun as TrainingRun,
        collect_training_runs as collect_training_runs,
        record_training as record_training,
        file_revision as file_revision,
        write_json as write_json,
        now as now,
        git as git,
    )

from src.res.model.lifecycle import training_history as _implementation

__all__ = ['TrainingRun', 'collect_training_runs', 'record_training', 'file_revision', 'write_json', 'now', 'git']

sys.modules[__name__] = _implementation
