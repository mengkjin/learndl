"""Compatibility alias for src.res.model.evaluation.resume_evaluation."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.evaluation.resume_evaluation import (
        EvaluationResume as EvaluationResume,
        evaluation_label_state as evaluation_label_state,
    )

from src.res.model.evaluation import resume_evaluation as _implementation

__all__ = ['EvaluationResume', 'evaluation_label_state']

sys.modules[__name__] = _implementation
