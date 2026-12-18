"""Read pause deadlines from the scheduler and the isolated backup worker."""
from __future__ import annotations

__all__ = ['Pause', 'PauseScope', 'SCOPES', 'LEGACY_MARKER', 'PAUSE_STATE', 'MAX_MINUTES', 'read_pauses',
           'CONTRACT_CUTOVER', 'contract_cutover']

import json
import os
from pathlib import Path
from typing import Literal, TypedDict

PauseScope = Literal['business', 'system']
SCOPES: tuple[PauseScope, ...] = ('business', 'system')
LEGACY_MARKER = 'automatic-tasks.paused'
PAUSE_STATE = 'automatic-task-pauses.json'
CONTRACT_CUTOVER = 'contract-cutover.json'
MAX_MINUTES = 240


class Pause(TypedDict):
    started_at: float
    expires_at: float


def contract_cutover(directory: Path) -> tuple[str | None, set[PauseScope]]:
    """Read the hold that survives a contract migration's timed operator pause."""
    try:
        row = json.loads((directory / CONTRACT_CUTOVER).read_text())
    except FileNotFoundError:
        return None, set()
    target, scopes = row['target'], row['scopes']
    if (not isinstance(target, str) or len(target) != 40 or any(c not in '0123456789abcdef' for c in target)
            or not isinstance(scopes, list) or any(scope not in SCOPES for scope in scopes)):
        raise ValueError('Invalid contract migration hold')
    return target, set(scopes)


def _deadline(data: object) -> Pause:
    if isinstance(data, dict):
        started_at, expires_at = data.get('started_at'), data.get('expires_at')
        if (isinstance(started_at, (int, float)) and isinstance(expires_at, (int, float))
                and not isinstance(started_at, bool) and not isinstance(expires_at, bool)
                and 0 <= started_at < expires_at <= started_at + MAX_MINUTES * 60):
            return {'started_at': started_at, 'expires_at': expires_at}
    raise ValueError('Invalid Watchdog pause deadline')


def read_pauses(directory: Path) -> dict[PauseScope, Pause]:
    """A legacy global pause keeps both scopes paused until it expires or is split."""
    deadline: Pause
    try:
        with (directory / LEGACY_MARKER).open() as stream:
            content = stream.read()
            if content:
                deadline = _deadline(json.loads(content))
            else:
                started_at = os.fstat(stream.fileno()).st_mtime
                deadline = {'started_at': started_at, 'expires_at': started_at + MAX_MINUTES * 60}
    except FileNotFoundError:
        try:
            states = json.loads((directory / PAUSE_STATE).read_text())
        except FileNotFoundError:
            return {}
        if not isinstance(states, dict) or set(states) - set(SCOPES):
            raise ValueError('Invalid Watchdog pause state')
        return {scope: _deadline(states[scope]) for scope in SCOPES if scope in states}
    return dict.fromkeys(SCOPES, deadline)
