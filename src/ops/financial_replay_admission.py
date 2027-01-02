"""Read readiness and the operator handoff request for the admitted v4 generation."""
from __future__ import annotations

from pathlib import Path

__all__ = [
    'REVIEWED_REPLAY', 'REPLAY_GENERATION_ENV', 'JOB_KEY', 'WAITING_FOR_BASELINE', 'PRIORITY_REQUEST', 'VALUES_HOLD',
    'baseline_ready', 'priority_requested',
]

REVIEWED_REPLAY = 'financial_history_replay_v4'
REPLAY_GENERATION_ENV = 'LEARNDL_FINANCIAL_REPLAY_GENERATION'
JOB_KEY = f'financial_history_replay/{REVIEWED_REPLAY}'
WAITING_FOR_BASELINE = 'Financial replay requires an admitted production baseline and comparison policy'
PRIORITY_REQUEST = 'prioritize-v4'
VALUES_HOLD = 'hold-after-values.json'


def baseline_ready(machine: Path) -> bool:
    """Recognize the final policy and snapshot markers written by admission."""
    replay = machine / 'financial_version_replays' / 'v4'
    snapshot = machine / 'financial_version_snapshots' / 'v4'
    return (replay / 'comparison.json').is_file() and (snapshot / 'snapshot-id').is_file()


def priority_requested(machine: Path) -> bool:
    """Keep a request effective only while this admitted generation can advance."""
    replay = machine / 'financial_version_replays' / 'v4'
    return ((replay / PRIORITY_REQUEST).is_file() and baseline_ready(machine)
            and not any((replay / name).exists() for name in (VALUES_HOLD, 'paused.json', 'computed.json', 'stop')))
