"""Compatibility exports for src.res.model.runtime.trainer."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.res.model.training.pipeline import (
        BasePipeline as BasePipeline,
        TrainerPipeline as TrainerPipeline,
    )
    from src.res.model.training.optimizer import (
        Optimizer as Optimizer,
    )
    from src.res.model.training.status import (
        EpochEvent as EpochEvent,
        EpochRecord as EpochRecord,
        FittingEpochs as FittingEpochs,
        TrainerStatus as TrainerStatus,
    )
    from src.res.model.training.base_trainer import (
        BaseTrainer as BaseTrainer,
    )
    from src.res.model.training.base_callback import (
        BaseCallBack as BaseCallBack,
    )
    from src.res.model.training.pred_recorder import (
        PredRecorder as PredRecorder,
    )
    from src.res.model.prediction.predictor_model import (
        PredictorModel as PredictorModel,
    )
    from src.res.model.training.texts import (
        TrainerTexts as TrainerTexts,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    'src.res.model.training.pipeline': ('BasePipeline', 'TrainerPipeline'),
    'src.res.model.training.optimizer': ('Optimizer',),
    'src.res.model.training.status': ('EpochEvent', 'EpochRecord', 'FittingEpochs', 'TrainerStatus'),
    'src.res.model.training.base_trainer': ('BaseTrainer',),
    'src.res.model.training.base_callback': ('BaseCallBack',),
    'src.res.model.training.pred_recorder': ('PredRecorder',),
    'src.res.model.prediction.predictor_model': ('PredictorModel',),
    'src.res.model.training.texts': ('TrainerTexts',),
})
