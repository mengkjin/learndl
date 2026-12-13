"""Rebuild the exact stock factor jobs in a frozen rollback window."""
from __future__ import annotations

from typing import TypeAlias

from src.automation.scheduling.rollback_control import RollbackWindow
from src.data import DATAVENDOR
from src.proj import Base
from src.res.factor.calculator import StockFactorUpdater
from src.res.factor.calculator.update_jobs import UpdateJobDate

from .rollback_transaction import RollbackStage

__all__ = ['stock_factor_stage']

_StockJobs: TypeAlias = tuple[UpdateJobDate, ...]


def _collect(updater: StockFactorUpdater, window: RollbackWindow) -> _StockJobs:
    updater.collect_jobs(window.source_start, window.cutoff, overwrite=True)
    jobs = []
    for job in updater.jobs:
        if not isinstance(job, UpdateJobDate):
            raise TypeError('Stock factor rollback requires explicitly dated jobs')
        if not window.source_start <= job.date <= window.cutoff:
            raise ValueError(f'Stock factor job {job} is outside the rollback window')
        jobs.append(job)
    return tuple(jobs)


def stock_factor_stage(window: RollbackWindow) -> RollbackStage | None:
    """Use the normal factor executor and fail on any unverified cross-section."""
    updater = StockFactorUpdater()
    jobs = _collect(updater, window)
    if not jobs:
        return None
    outputs = tuple(job.calc.target_path(job.date) for job in jobs)

    def write() -> None:
        DATAVENDOR.clear_all()
        planned = _collect(updater, window)
        if outputs != tuple(job.calc.target_path(job.date) for job in planned):
            raise ValueError('Stock factor job inventory changed after rollback planning')
        if updater.process_collected_jobs() != Base.UpdateFlag.SUCCESS:
            raise RuntimeError('Stock factor rollback did not finish all planned jobs')

    def verify() -> None:
        for job in jobs:
            frame = job.calc.load_factor(job.date)
            if frame.empty or 'secid' not in frame or not frame['secid'].is_unique:
                raise ValueError(f'Incomplete stock factor rollback output for {job}')
            job.calc.validate_value(frame, job.date, strict=True)

    return RollbackStage('stock-factors', outputs, write, verify)
