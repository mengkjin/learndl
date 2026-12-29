"""Load fit callbacks individually when selected."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .param_control import (
        LearnRateReset as LearnRateReset,
    )
    from .retrain import (
        BadAttemptRetrain as BadAttemptRetrain,
    )
    from .performance import (
        MemoryOptimization as MemoryOptimization,
        MemoryOptimizationOption as MemoryOptimizationOption,
    )
    from .early_stop import (
        EarlyStoppage as EarlyStoppage,
        arr_plateau as arr_plateau,
        arr_peaked as arr_peaked,
        arr_converge as arr_converge,
    )
    from .activation_checkpointing import (
        ActivationCheckpointing as ActivationCheckpointing,
    )
    from .phase_controller import (
        PhaseController as PhaseController,
    )
    from .full_epoch_budget import (
        FullEpochBudget as FullEpochBudget,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.param_control': ('LearnRateReset',),
    '.retrain': ('BadAttemptRetrain',),
    '.performance': ('MemoryOptimization', 'MemoryOptimizationOption'),
    '.early_stop': ('EarlyStoppage', 'arr_plateau', 'arr_peaked', 'arr_converge'),
    '.activation_checkpointing': ('ActivationCheckpointing',),
    '.phase_controller': ('PhaseController',),
    '.full_epoch_budget': ('FullEpochBudget',),
})
