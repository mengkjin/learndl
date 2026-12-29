"""Run the schedule's ordered training phases against model-owned objectives."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Protocol, runtime_checkable

from src.proj.bases import FittingEventType
from src.res.algo.nn.phase import PhaseContext, PhaseSpec, TrainingPhaseMixin
from src.res.model.training.base_callback import BaseCallBack
from src.res.model.config.phases import PhaseOptions
from src.res.model.evaluation.metric.metric_result import EpochMetricResult

__all__ = ['PhaseController']


@runtime_checkable
class _PhasePredictor(Protocol):
    def enter_training_phase(self, name: str, source: tuple[int, int] | None,
                             optimizer: str, lr_multiplier: float) -> None: ...


@dataclass(frozen=True)
class _Phase:
    name: str
    spec: PhaseSpec
    max_epochs: int
    init_from: str = 'previous_best'
    optimizer: str = 'reset'
    lr_multiplier: float = 1.


def _resolve_plan(net: TrainingPhaseMixin, phases: list[PhaseOptions]) -> list[_Phase]:
    specs = net.phase_specs()
    plan = []
    for index, options in enumerate(phases):
        name = options['name']
        if name not in specs:
            raise ValueError(f'{type(net).__name__} does not support phase {name!r}. Available phases: {list(specs)}')
        spec = specs[name]
        if index == 0 and spec.requires_previous:
            raise ValueError(f'Phase {name!r} requires a previous training phase')
        if index == len(phases) - 1 and not spec.can_finish:
            raise ValueError(f'Phase {name!r} cannot be the final training phase')
        budget = options['max_epochs']
        spec = replace(spec, min_epochs=options.get('min_epochs', min(spec.min_epochs, budget)),
                       patience=options.get('patience', spec.patience), min_delta=options.get('min_delta', spec.min_delta))
        plan.append(_Phase(name, spec, budget, options.get('init_from', 'previous_best'),
                           options.get('optimizer', 'reset'), options.get('lr_multiplier', 1.)))
    return plan


def _metrics(row: EpochMetricResult) -> dict[str, float]:
    result = {}
    for dataset in ('train', 'valid'):
        for kind in ('loss', 'accuracy'):
            for key, value in row.metrics(dataset, kind).items():
                result[f'{dataset}.{key}'] = float(value)
        for key in ('rankic', 'total_accuracy', 'total_loss'):
            result[f'{dataset}.{key}'] = float(getattr(row, f'{dataset}_{key}'))
    return result


@dataclass
class _PhaseState:
    index: int
    phase: _Phase
    history: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = -1
    best_metrics: dict[str, float] = field(default_factory=dict)
    reference: float | None = None
    stale_epochs: int = 0

    def observe(self, row: EpochMetricResult) -> PhaseContext:
        spec = self.phase.spec
        metrics = _metrics(row)
        if spec.monitor not in metrics:
            raise ValueError(f'Unknown monitor {spec.monitor!r} in phase {self.phase.name}. Metrics: {sorted(metrics)}')
        self.history.append(metrics)
        direction = 1 if spec.mode == 'max' else -1
        score = direction * metrics[spec.monitor]
        # Preserve the actual best weights even for improvements below min_delta.
        if math.isfinite(score) and (not self.best_metrics or score > direction * self.best_metrics[spec.monitor]):
            self.best_metrics = metrics
            self.best_epoch = row.epoch
        if math.isfinite(score) and (self.reference is None or score > self.reference + spec.min_delta):
            self.reference = score
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        return PhaseContext(
            phase=self.phase.name, phase_epoch=len(self.history), metrics=metrics, best_metrics=self.best_metrics,
            stale_epochs=self.stale_epochs, history=tuple(self.history),
            default_ready=spec.patience is not None and self.stale_epochs >= spec.patience,
        )


class PhaseController(BaseCallBack):
    """Advance after validation, applying the winning event at the next epoch boundary."""
    OverrideCallbacks = ['EarlyStoppage']
    CB_ORDER = -10

    def on_new_attempt(self):
        net = self.model.persist_net()
        if not isinstance(net, TrainingPhaseMixin):
            raise ValueError(f'train.phases requires TrainingPhaseMixin, got {type(net).__name__}')
        self.plan = _resolve_plan(net, self.config.training_phases)
        self.state: _PhaseState | None = None

    def on_fit_epoch_start(self):
        # TrainerStatus has advanced. A simultaneous retry has already cleared
        # state via on_new_attempt, so it cannot apply a stale transition.
        index = self.status.phase
        previous = self.state
        if previous is not None and previous.index == index:
            return
        phase = self.plan[index]
        source = None
        if previous is not None:
            epoch = previous.best_epoch if phase.init_from == 'previous_best' else self.status.epoch - 1
            source = (epoch, previous.index)
        model = self.model
        if not isinstance(model, _PhasePredictor):
            raise ValueError(f'Phase switching requires a phase-aware predictor, got {type(model).__name__}')
        model.enter_training_phase(phase.name, source, phase.optimizer, phase.lr_multiplier)
        if previous is not None:
            self.checkpoint.disjoin(self, previous.best_epoch, previous.index)
            self.checkpoint.release_phase_buffer(previous.index, self.status.epoch - 1)
        self.state = _PhaseState(index, phase)
        self.status.set_milestone_epoch(self.status.epoch)
        self.status.current.details.update(phase_name=phase.name, source_checkpoint=source)
        self.trainer.on_new_phase()

    def on_validation_epoch_end(self):
        state = self.state
        if state is None:
            raise RuntimeError('Validation without an active training phase')
        if self.metrics.epoch_train_metrics.nanloss:
            # BadAttemptRetrain owns NaN redos. Never nominate those weights.
            return
        row = self.metrics.attempt_metrics.latest_epoch()
        if row is None or (row.phase, row.epoch) != (state.index, self.status.epoch):
            raise RuntimeError('Missing current epoch metrics for phase transition')
        old_best = state.best_epoch
        context = state.observe(row)
        phase = state.phase
        final = state.index == len(self.plan) - 1
        if not final and state.best_epoch != old_best:
            self.checkpoint.join(self, state.best_epoch, state.index)
            if old_best >= 0:
                self.checkpoint.disjoin(self, old_best, state.index)

        self.status.current.details.update(phase_name=phase.name, phase_epoch=context.phase_epoch,
                                           phase_best_epoch=state.best_epoch, stale_epochs=state.stale_epochs)
        exhausted = context.phase_epoch >= phase.max_epochs
        if not exhausted:
            if context.phase_epoch < phase.spec.min_epochs:
                return
            net = self.model.persist_net()
            if not isinstance(net, TrainingPhaseMixin):
                raise ValueError(f'train.phases requires TrainingPhaseMixin, got {type(net).__name__}')
            if not net.phase_ready(context):
                return
        if state.best_epoch < 0:
            raise ValueError(f'No finite {phase.spec.monitor} in phase {phase.name}')
        reason = 'budget' if exhausted else 'converged'
        target = 'end attempt' if final else self.plan[state.index + 1].name
        self.status.add_epoch_event(
            FittingEventType.END_ATTEMPT if final else FittingEventType.NEW_PHASE,
            f'Phase {reason}', epoch=state.best_epoch,
            message=(f'{phase.name} -> {target} ({reason}, {context.phase_epoch} epochs), '
                     f'best {phase.spec.monitor}={state.best_metrics[phase.spec.monitor]:.6g} at epoch {state.best_epoch}'),
            details=dict(self.status.current.details),
        )

    def on_fit_epoch_end(self):
        if self.metrics.epoch_train_metrics.nanloss and self.status.current.continue_status not in (
            'redo_attempt', 'new_attempt',
        ):
            raise FloatingPointError(f'NaN at {self.status.epoch_key} without an attempt retry')
