"""Rebuild CNE5 exposures, residuals and risk for affected sessions."""
from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import numpy as np
import pandas as pd

from src.automation.scheduling.rollback_control import RollbackWindow
from src.data import DATAVENDOR
from src.proj import CALENDAR, Const, DB
from src.proj.db.interface.db_path import DBPath
from src.res.factor.risk import TuShareCNE5_Calculator

from .rollback_transaction import RollbackStage

__all__ = ['risk_model_stage']

_TABLE = 'models'
_KEYS = ('tushare_cne5_exp', 'tushare_cne5_coef', 'tushare_cne5_res', 'tushare_cne5_cov', 'tushare_cne5_spec')
_REQUIRED = (
    ('secid', 'estuniv', 'weight', 'market'),
    ('factor_name', 'coef', 'tvalue'),
    ('secid', 'resid'),
    ('factor_name', 'market'),
    ('secid', 'spec_risk'),
)


def _normalize(frame: pd.DataFrame, key: str, date: int) -> pd.DataFrame:
    schema = _REQUIRED[_KEYS.index(key)]
    if schema[0] not in frame.columns and schema[0] in frame.index.names:
        frame = frame.reset_index()
    if (frame.empty or not set(schema).issubset(frame.columns)
            or frame[schema[0]].isna().any() or not frame[schema[0]].is_unique
            or not np.isfinite(frame[schema[-1]].to_numpy(dtype=float)).any()):
        raise ValueError(f'Incomplete CNE5 output {key} at {date}')
    if key == 'tushare_cne5_cov':
        factors = set(Const.Factor.RISK.common)
        if (set(frame['factor_name']) != factors or set(frame.columns) - {'factor_name'} != factors
                or not np.isfinite(frame.drop(columns='factor_name').to_numpy(dtype=float)).all()):
            raise ValueError(f'Incomplete CNE5 covariance matrix at {date}')
    return frame


def risk_model_stage(window: RollbackWindow, other_inputs: Collection[Path]) -> RollbackStage:
    """Declare CNE5 outputs using verified daily sources and frozen warmup inputs."""
    calc_type = TuShareCNE5_Calculator
    dates = tuple(map(int, CALENDAR.range(window.source_start, window.cutoff, 'td', until_today=False)))
    if not dates or dates[0] != window.source_start or dates[-1] != window.cutoff:
        raise ValueError('The risk model requires the complete affected trading-session range')

    def check_cutoff() -> None:
        for key in _KEYS:
            last = DBPath(_TABLE, key).max_date(cache=False)
            if last > window.cutoff:
                raise ValueError(f'The CNE5 cutoff would leave stale {key} outputs through {last}')

    check_cutoff()
    trailing = tuple(int(date) for date in CALENDAR.trailing(dates[0], calc_type.RISK_WINDOW)
                     if calc_type.START_DATE <= date < dates[0])
    historical_outputs = (
        DB.path(_TABLE, _KEYS[0], window.trusted),
        *(DB.path(_TABLE, key, date) for key in _KEYS[1:3] for date in trailing),
    )
    inputs = tuple(sorted(set(historical_outputs).union(other_inputs)))
    if missing := [path for path in historical_outputs if not path.is_file()]:
        raise FileNotFoundError(f'CNE5 warmup input is missing: {missing[0]}')
    requires = tuple(DB.path('trade', key, date) for date in dates for key in ('day', 'day_val'))
    outputs = tuple(DB.path(_TABLE, key, date) for date in dates for key in _KEYS)

    def write() -> None:
        check_cutoff()
        DATAVENDOR.clear_all()
        engine = calc_type(strict_history=True)
        for job in ('exposure', 'risk'):
            for date in dates:
                for key, frame in engine.calculate_outputs(date, job).items():
                    if not DB.save(_normalize(frame, key, date), _TABLE, key, date, vb_level='never'):
                        raise OSError(f'Could not publish {key} at {date}')

    def verify() -> None:
        check_cutoff()
        for date in dates:
            for key in _KEYS:
                frame = DB.load(_TABLE, key, date, vb_level='never', missing_ok=False)
                _normalize(frame, key, date)

    return RollbackStage('risk-model', outputs, write, verify, inputs=inputs, requires=requires)
