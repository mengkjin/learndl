"""Public model prediction interfaces."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .testor import (
        ModelTestor as ModelTestor,
    )
    from .predictor import (
        ArchivedPredictorModel as ArchivedPredictorModel,
    )
    from .predictor_model import (
        PredictorModel as PredictorModel,
    )
    from .calculator import (
        ModelCalculator as ModelCalculator,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.testor': ('ModelTestor',),
    '.predictor': ('ArchivedPredictorModel',),
    '.predictor_model': ('PredictorModel',),
    '.calculator': ('ModelCalculator',),
})
