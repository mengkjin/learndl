"""Compatibility exports for src.res.model.model_module.module."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.res.model.prediction.module.boost import (
        BoostPredictor as BoostPredictor,
    )
    from src.res.model.prediction.module.nn import (
        NNPredictor as NNPredictor,
    )
    from src.res.model.prediction.module.nn_boost import (
        NNBoost as NNBoost,
    )
    from src.res.model.prediction.module.module_selector import (
        get_predictor_module as get_predictor_module,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    'src.res.model.prediction.module.boost': ('BoostPredictor',),
    'src.res.model.prediction.module.nn': ('NNPredictor',),
    'src.res.model.prediction.module.nn_boost': ('NNBoost',),
    'src.res.model.prediction.module.module_selector': ('get_predictor_module',),
})
