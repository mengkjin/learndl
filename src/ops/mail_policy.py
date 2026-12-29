"""Select routine personal notifications for archive-only delivery from producer state."""
from __future__ import annotations

import re

__all__ = ['routine_task', 'routine_run', 'routine_git', 'routine_maintenance']


def routine_task(task: str, status: str) -> bool:
    return status == 'Success' and task in {
        'train_schedule_model', 'production_model_update', 'resume_testing', 'train_rl_experiment',
    }


def routine_run(kind: str, run: dict, current: dict, evidence: dict) -> bool:
    if run.get('task') in {'announcement_update', 'storage_insights'}:
        return True
    if kind in {'production_waiting', 'production_training'}:
        return True
    if (run.get('owner') != 'idle_worklist' or run.get('training_priority') == 'promotion'
            or run.get('task_kind') not in {None, 'maintenance_resume', 'rl_experiment', 'non_production_model_update'}):
        return False
    if kind == 'started':
        return True
    # A finished event also covers signals, launcher failures and failed Python exits.
    return (kind == 'finished' and run.get('phase') == current.get('phase') == 'complete'
            and current.get('returncode') == 0 and 'term_at' not in current
            and evidence.get('script_outcome') in {None, 'success'}
            and evidence.get('training_status') not in {'failed', 'interrupted'}
            and not evidence.get('error'))


def routine_git(data: dict) -> bool:
    if data.get('kind') == 'version_patch_success':
        return True
    # Unknown installation state and any additional follow-up require attention.
    return data.get('kind') is None and data.get('follow_up') == ['Watchdog installation: current']


def routine_maintenance(channel: str, status: str, detail: str) -> bool:
    if 'Financial PIT conflict' in detail:
        return False
    if channel == 'continuous_maintenance':
        return status in {'stage complete', 'stage progress', 'worklist changed'}
    return channel == 'nightly_maintenance' and bool(re.fullmatch(r'(?:\d{4}-\d{2}-\d{2} )?complete', status))
