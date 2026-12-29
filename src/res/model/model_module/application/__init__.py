"""Compatibility exports for src.res.model.model_module.application."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.res.model.prediction.predictor import (
        ArchivedPredictorModel as ArchivedPredictorModel,
    )
    from src.res.model.evaluation.testor import (
        ModelTestor as ModelTestor,
    )
    from src.res.model.training.trainer import (
        ModelTrainer as ModelTrainer,
    )
    from src.res.model.evaluation.fmp_builder import (
        ModelPortfolioBuilder as ModelPortfolioBuilder,
    )
    from src.res.model.prediction.calculator import (
        ModelCalculator as ModelCalculator,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    'src.res.model.prediction.predictor': ('ArchivedPredictorModel',),
    'src.res.model.evaluation.testor': ('ModelTestor',),
    'src.res.model.training.trainer': ('ModelTrainer',),
    'src.res.model.evaluation.fmp_builder': ('ModelPortfolioBuilder',),
    'src.res.model.prediction.calculator': ('ModelCalculator',),
})
