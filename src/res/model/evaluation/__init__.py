"""Public model evaluation interfaces."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .testor import (
        ModelTestor as ModelTestor,
    )
    from .fmp_builder import (
        ModelPortfolioBuilder as ModelPortfolioBuilder,
    )
    from .resume_evaluation import (
        EvaluationResume as EvaluationResume,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.testor': ('ModelTestor',),
    '.fmp_builder': ('ModelPortfolioBuilder',),
    '.resume_evaluation': ('EvaluationResume',),
})
