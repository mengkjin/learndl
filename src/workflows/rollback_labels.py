"""Plan forward labels with a fixed maturity cutoff during rollback."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.automation.scheduling.rollback_control import RollbackWindow
from src.data.loader import RISK, TRADE
from src.data.update.custom.labels import ClassicLabelsUpdater
from src.proj import CALENDAR, DB

from .rollback_transaction import RollbackStage

__all__ = ['label_stage']


@dataclass(frozen=True)
class _Label:
    date: int
    days: int
    lag1: bool
    price: str
    key: str

    @property
    def start(self) -> int:
        return int(CALENDAR.td(self.date, self.lag1))

    @property
    def end(self) -> int:
        return int(CALENDAR.td(self.date, self.days + self.lag1))


def _jobs(window: RollbackWindow) -> tuple[_Label, ...]:
    labels = []
    for days, lag1, price, key in ClassicLabelsUpdater.label_jobs():
        horizon = days + lag1
        start = max(int(CALENDAR.td(window.source_start, -horizon)), ClassicLabelsUpdater.START_DATE)
        end = int(CALENDAR.td(window.cutoff, -horizon))
        if start <= end:
            labels.extend(_Label(int(date), days, lag1, price, key)
                          for date in CALENDAR.range(start, end, 'td', until_today=False))
    if not labels or any(label.date < window.derived_start for label in labels):
        raise ValueError('The frozen rollback window does not cover the affected forward labels')
    return tuple(labels)


def _price_dates(jobs: tuple[_Label, ...]) -> set[int]:
    return {date for label in jobs for date in (label.start, label.end)}


def _residual_dates(jobs: tuple[_Label, ...]) -> set[int]:
    return {int(date) for label in jobs if label.price == 'close' and label.days >= 5
            for date in CALENDAR.range(label.start, label.end, 'td', until_today=False)}


def _read_inputs(jobs: tuple[_Label, ...]) -> None:
    # A retry may occur in the same process after restoring a partially written stage.
    TRADE.clear_all()
    RISK.clear_all()
    for date in sorted(_price_dates(jobs)):
        panel = DB.load('trade', 'adjprice', date, vb_level='never', missing_ok=False)
        if panel.empty:
            raise ValueError(f'Missing adjusted prices for rollback labels at {date}')
    for date in sorted(_residual_dates(jobs)):
        frame = RISK.get_res(date)
        if frame.empty or 'resid' not in frame or not np.isfinite(frame['resid']).any():
            raise ValueError(f'Missing residual returns for rollback labels at {date}')


def _calculate(label: _Label) -> pd.DataFrame:
    frame = ClassicLabelsUpdater.calculate(label.date, label.days, label.lag1, label.price)
    if frame is None or frame.empty or not frame['secid'].is_unique:
        raise ValueError(f'Incomplete rollback label {label.key} at {label.date}')
    fields = frame.drop(columns='secid')
    if fields.empty or not np.isfinite(fields.to_numpy(dtype=float)).any(axis=0).all():
        raise ValueError(f'No finite values in rollback label {label.key} at {label.date}')
    return frame.sort_values('secid').reset_index(drop=True)


def label_stage(window: RollbackWindow) -> RollbackStage:
    """Declare only affected labels which mature by the frozen source cutoff."""
    jobs = _jobs(window)
    source = ClassicLabelsUpdater.DB_SRC
    outputs = tuple(DB.path(source, label.key, label.date) for label in jobs)

    def write() -> None:
        _read_inputs(jobs)
        for label in jobs:
            if not DB.save(_calculate(label), source, label.key, label.date, vb_level='never'):
                raise OSError(f'Could not publish rollback label {label.key} at {label.date}')

    def verify() -> None:
        _read_inputs(jobs)
        for label in jobs:
            frame = DB.load(source, label.key, label.date, vb_level='never', missing_ok=False)
            pd.testing.assert_frame_equal(
                frame.sort_values('secid').reset_index(drop=True), _calculate(label), check_dtype=False,
            )

    requires = [DB.path('information', 'list_day_price')]
    inputs = []
    for dates, table, key in ((_price_dates(jobs), 'trade', 'adjprice'),
                              (_residual_dates(jobs), 'models', 'tushare_cne5_res')):
        for date in sorted(dates):
            target = requires if date >= window.source_start else inputs
            target.append(DB.path(table, key, date))
    return RollbackStage('forward-labels', outputs, write, verify, inputs=tuple(inputs), requires=tuple(requires))
