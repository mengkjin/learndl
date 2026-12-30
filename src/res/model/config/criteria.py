"""Ordered model hook names used by both metric selection and configuration display."""
from __future__ import annotations

__all__ = ['LOSS_HOOKS', 'ACCURACY_HOOKS']

LOSS_HOOKS = ['loss', 'Loss', 'LossFunction', 'loss_function', 'losses', 'Losses']
ACCURACY_HOOKS = ['accuracy', 'Accuracy', 'AccuracyFunction', 'accuracy_function', 'accuracies', 'Accuracies']
