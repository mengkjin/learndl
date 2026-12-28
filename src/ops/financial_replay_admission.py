"""Read readiness and the operator handoff request for the admitted v4 generation."""
from __future__ import annotations

from pathlib import Path

__all__ = ['JOB_KEY', 'WAITING_FOR_BASELINE', 'PRIORITY_REQUEST', 'baseline_ready', 'priority_requested']

JOB_KEY = 'financial_history_replay/financial_history_replay_v4'
WAITING_FOR_BASELINE = 'Financial replay requires an admitted production baseline and comparison policy'
PRIORITY_REQUEST = 'prioritize-v4'


def baseline_ready(machine: Path) -> bool:
    """Recognize the final policy and snapshot markers written by admission."""
    replay = machine / 'financial_version_replays' / 'v4'
    snapshot = machine / 'financial_version_snapshots' / 'v4'
    return (replay / 'comparison.json').is_file() and (snapshot / 'snapshot-id').is_file()


def priority_requested(machine: Path) -> bool:
    """Keep a request effective only while this admitted generation can advance."""
    replay = machine / 'financial_version_replays' / 'v4'
    return ((replay / PRIORITY_REQUEST).is_file() and baseline_ready(machine)
            and not any((replay / name).exists() for name in ('paused.json', 'computed.json', 'stop')))
