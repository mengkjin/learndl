"""Check training and managed task activity without starting maintenance workers."""
from __future__ import annotations

import json

import psutil

from .run_store import active_runs

__all__ = ['CONTINUOUS_TASK', 'training_blocker']

CONTINUOUS_TASK = 'continuous_maintenance'


def training_blocker(exclude_run_id: str | None = None, *, allow_exited_continuous: bool = False) -> str | None:
    """FitLock plus full lifecycle records cover data loading and final evaluation."""
    from src.proj import PATH
    from src.proj.util.script import FitLock

    if FitLock.is_held():
        return 'fit lock occupied'
    for run in active_runs():
        if run['id'] == exclude_run_id:
            continue
        # The supervisor writes this after the child and its descendants exit.
        # The watchdog can finalize the run row after Git takes the leases.
        if allow_exited_continuous and run.get('owner') == CONTINUOUS_TASK and 'exited_at' in run:
            continue
        pid = f' (PID {run["pid"]})' if run.get('pid') else ''
        return f'managed task {run["id"]}{pid} is active'
    for path in (PATH.lc_machine / 'training_history').glob('*/run.json'):
        try:
            run = json.loads(path.read_text())
            if run['status'] != 'running':
                continue
            process = psutil.Process(run['pid'])
            if abs(process.create_time() - run['process_created']) < .01 and process.status() != psutil.STATUS_ZOMBIE:
                return f'training/evaluation pipeline is active (run {path.parent.name}, PID {run["pid"]})'
        except psutil.NoSuchProcess:
            continue
        except (OSError, psutil.Error, ValueError, KeyError, TypeError):
            return 'training activity cannot be verified'
    return None
