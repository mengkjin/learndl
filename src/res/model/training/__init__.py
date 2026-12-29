"""Public exports for src.res.model.training."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .context import TrainingContext as TrainingContext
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
    from src.res.model.training.texts import (
        TrainerTexts as TrainerTexts,
    )
    from src.res.model.training.trainer import (
        ModelTrainer as ModelTrainer,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.context': ('TrainingContext',),
    'src.res.model.training.pipeline': ('BasePipeline', 'TrainerPipeline'),
    'src.res.model.training.optimizer': ('Optimizer',),
    'src.res.model.training.status': ('EpochEvent', 'EpochRecord', 'FittingEpochs', 'TrainerStatus'),
    'src.res.model.training.base_trainer': ('BaseTrainer',),
    'src.res.model.training.base_callback': ('BaseCallBack',),
    'src.res.model.training.pred_recorder': ('PredRecorder',),
    'src.res.model.training.texts': ('TrainerTexts',),
    'src.res.model.training.trainer': ('ModelTrainer',),
})
