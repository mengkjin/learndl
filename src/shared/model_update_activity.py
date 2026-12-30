"""Stable activity identity used by automatic updates, task records and mail."""
from __future__ import annotations

__all__ = ['AutomaticUpdateWaiting', 'MODEL_UPDATE', 'MODEL_UPDATE_COMMAND', 'is_model_update', 'has_model_update_identity', 'task_command']

MODEL_UPDATE = 'non_production_model_update'
MODEL_UPDATE_COMMAND = f'watchdog / idle_worklist / {MODEL_UPDATE}'


def is_model_update(run: dict) -> bool:
    """Identify a direct update or its dedicated maintenance continuation."""
    return run.get('owner') == 'idle_worklist' and (
        run.get('task_kind') == MODEL_UPDATE
        or (run.get('task_kind') == 'maintenance_resume' and run.get('training_priority') == 'non_production'))


def has_model_update_identity(run: dict) -> bool:
    """Only identified automatic runs use per-model receipts instead of generic run events."""
    return bool(run.get('model_update_work_id') and is_model_update(run))


def task_command(run: dict, default: str) -> str:
    if is_model_update(run):
        return MODEL_UPDATE_COMMAND
    return f'watchdog / {run.get("owner", default)} / {run.get("task_kind", default)}'


class AutomaticUpdateWaiting(ValueError):
    """An automatic run can safely retry after its dependency is ready."""
