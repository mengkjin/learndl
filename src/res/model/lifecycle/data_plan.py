"""Plan model dates, inclusive training cutoffs and purged folds before slicing any tensors."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.proj import CALENDAR, MACHINE
from src.res.model.config.label_spec import LabelSpec
from .factor_sequence_plan import select_fold
from .state import LifecycleState

if TYPE_CHECKING:
    from src.proj.bases.classes.bound_logger import ModuleLogger
    from src.res.model.config.config import ModelConfig

__all__ = ['DatePlan', 'FitWindow', 'EvaluationWindow', 'date_plan', 'fit_window', 'evaluation_window',
           'previous_month_nodes', 'explicit_split']


@dataclass(frozen=True)
class DatePlan:
    data_dates: np.ndarray
    model_dates: np.ndarray
    test_dates: np.ndarray
    skip_test: bool = False


@dataclass(frozen=True)
class FitWindow:
    end: int  # Exclusive row bound on the loaded date axis.
    cutoff: int
    frozen: bool


@dataclass(frozen=True)
class EvaluationWindow:
    begin: int
    end: int
    early_dates: np.ndarray
    test_dates: np.ndarray


def previous_month_nodes(dates: np.ndarray) -> np.ndarray:
    """One previous month-end trading day per candidate date, preserving order and duplicates."""
    if not len(dates):
        return np.array([], dtype=int)
    previous_month = CALENDAR.offset(dates // 100 * 100 + 1, offset=-1, type='cd')
    return CALENDAR.tds(previous_month)


def _check_calendar(dates: np.ndarray, logger: ModuleLogger) -> None:
    expected = CALENDAR.range(min(dates), max(dates), 'td')
    extra = np.setdiff1d(dates, expected)
    missing = np.setdiff1d(expected, dates)
    if not len(extra) and not len(missing):
        return
    logger.error('dates is not align with calendar dates!')
    if len(extra):
        logger.alert1(f'dates not in calendar dates: {extra}', idt=1, vb=1)
    if len(missing):
        logger.alert1(f'calendar dates not in dates: {missing}', idt=1, vb=1)
    if not MACHINE.platform_coding:
        raise ValueError('dates is not align with calendar dates!')


def date_plan(config: ModelConfig, axis: np.ndarray, *, begin: int, end: int,
              predict: bool, logger: ModuleLogger) -> DatePlan:
    """Filter the requested interval, keeping pre-interval history for node eligibility."""
    dates = axis[(axis >= begin) & (axis <= end)]
    folds = config.Param.get('train.factor_sequence.folds', [])
    rolling = config.requires_fit and not predict and not folds
    if len(dates):
        _check_calendar(dates, logger)
    elif not rolling:
        raise ValueError(f'dates is empty: {begin} , {end}')

    if folds and not predict:
        nodes, test = LifecycleState.fold_nodes(config, folds, dates)
        return DatePlan(dates, nodes, test)
    if not config.requires_fit:
        return DatePlan(dates, previous_month_nodes(dates), dates)
    if predict:
        return DatePlan(dates, dates[:1], dates[1:])

    nodes = np.asarray(LifecycleState.training_nodes(config, axis), dtype=int)
    if not len(nodes):
        raise ValueError(f'No model dates with available fit history in {begin}..{end}')
    test = dates[dates > nodes[0]]
    return DatePlan(dates, nodes, test, skip_test=not len(test))


def fit_window(config: ModelConfig, axis: np.ndarray, model_date: int, *, factor_sequence: bool) -> FitWindow:
    """Frozen schedules validate the exact sample dates separately in explicit_split."""
    cutoff = LifecycleState.fit_sample_cutoff(config, model_date)
    end = int(np.searchsorted(axis, cutoff, side='right'))
    if factor_sequence and (config.Param.get('train.factor_sequence.folds')
                            or config.Param.get('train.factor_sequence.train_dates')):
        return FitWindow(end, cutoff, frozen=True)
    if end == 0 or axis[end - 1] != cutoff:
        raise ValueError(f'Missing fit history through {cutoff} for model date {model_date}')
    for label in config.labels:
        horizon = LabelSpec.parse(label).horizon
        if horizon and sum(horizon) > config.skip_horizon + 1:
            raise ValueError(f'Label {label} crosses model date {model_date}; increase train.skip_horizon')
    return FitWindow(end, cutoff, frozen=False)


def evaluation_window(axis: np.ndarray, candidates: np.ndarray, *, start: int, end: int,
                      feature_length: int, label_length: int, resume_date: int | None = None) -> EvaluationWindow:
    """Keep label context separate from predicted dates and include feature history in the row slice."""
    if resume_date is not None:
        start = max(start, CALENDAR.td(resume_date, -1).as_int())
    before = axis[axis < min(candidates)][-label_length:] if len(candidates) else axis[:0]
    possible = np.concatenate([before, candidates])
    early = possible[possible < start][-(label_length - 1):] if label_length > 1 else possible[:0]
    test = possible[(possible >= start) & (possible <= end)]
    dates = np.concatenate([early, test])
    if not len(dates):
        # Keep just enough context to produce zero steps in the batch loader.
        return EvaluationWindow(len(axis) - feature_length, len(axis) - 1, early, test)
    begin_row = max(int(np.where(axis == dates[0])[0][0]) - feature_length + 1, 0)
    end_row = int(np.where(axis == dates[-1])[0][0]) + 1
    return EvaluationWindow(begin_row, end_row, early, test)


def explicit_split(config: ModelConfig, model_date: int, dates: Iterable[int]) -> dict[str, set[int]] | None:
    """Apply the lifecycle budget, then verify coverage and label maturity on both boundaries."""
    folds = config.Param.get('train.factor_sequence.folds', [])
    if folds:
        split = select_fold(folds, model_date)
    elif config.Param.get('train.factor_sequence.train_dates'):
        split = {key: config.Param[f'train.factor_sequence.{key}_dates'] for key in ('train', 'valid')}
    else:
        return None

    available = set(dates)
    split = LifecycleState.compressed_split(config, split, available)
    train, valid = set(split['train']), set(split['valid'])
    horizon = config.Param.get('train.dataloader.purge_horizon', 0)
    for label in config.labels:
        label_horizon = LabelSpec.parse(label).horizon
        if label_horizon:
            horizon = max(horizon, sum(label_horizon))
    if not train or not valid or int(CALENDAR.td(max(train), horizon)) >= min(valid):
        raise ValueError('Factor sequence train labels cross the validation boundary')
    if int(CALENDAR.td(max(valid), horizon)) > model_date:
        raise ValueError('Factor sequence validation labels cross the test boundary')
    for name, wanted in (('train', train), ('valid', valid)):
        if not wanted <= available:
            raise ValueError(f'Explicit {name} dates are absent from the loaded window')
    return {'train': train, 'valid': valid}
