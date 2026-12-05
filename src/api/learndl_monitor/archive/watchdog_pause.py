"""Read and change Watchdog pauses through the existing scheduler controls."""
from __future__ import annotations

from pathlib import Path
from time import time
from typing import Literal, NotRequired, TypedDict

from src.automation.scheduling import task_pause
from src.automation.scheduling.autofix_store import state_dir
from src.automation.scheduling.pause_state import Pause, PauseScope, read_pauses

__all__ = ['PauseStatus', 'change_pause', 'pause_status']

_SCOPES: dict[str, PauseScope | Literal['all']] = {'business': 'business', 'system': 'system', 'all': 'all'}


class PauseStatus(TypedDict):
    server: bool
    available: NotRequired[bool]
    can_control: NotRequired[bool]
    business: NotRequired[Pause | None]
    system: NotRequired[Pause | None]
    max_minutes: NotRequired[int]


def _read(directory: Path, *, guest: bool) -> PauseStatus:
    if not (directory / 'admission.lock').is_file():
        return {'server': True, 'available': False}
    try:
        pauses = read_pauses(directory)
    except (OSError, ValueError):
        return {'server': True, 'available': False}
    now = time()
    active = {scope: pause for scope, pause in pauses.items() if pause['expires_at'] > now}
    return {'server': True, 'available': True, 'can_control': not guest,
            'business': active.get('business'), 'system': active.get('system'), 'max_minutes': task_pause.MAX_MINUTES}


def pause_status(*, local_server: bool, guest: bool) -> PauseStatus:
    """Return the effective deadlines without touching expired records or replaying tasks."""
    return _read(state_dir(), guest=guest) if local_server else {'server': False}


def change_pause(data: dict[str, object]) -> PauseStatus:
    """Dispatch a validated operator action after the caller has checked access."""
    action, value = data.get('action'), data.get('scope')
    scope = _SCOPES.get(value) if isinstance(value, str) else None
    if scope is None:
        raise ValueError('Unknown Watchdog pause scope')
    directory = state_dir()
    if action == 'pause':
        minutes = data.get('minutes')
        if not isinstance(minutes, int) or isinstance(minutes, bool) or not 1 <= minutes <= task_pause.MAX_MINUTES:
            raise ValueError(f'Pause duration must be an integer from 1 to {task_pause.MAX_MINUTES} minutes.')
        task_pause.control('pause-tasks', directory, minutes=minutes, scope=scope, keep_later=scope == 'all')
    elif action == 'resume' and scope != 'all':
        task_pause.control('resume-tasks', directory, scope=scope)
    else:
        raise ValueError('Unknown Watchdog pause action or scope')
    return _read(directory, guest=False)
