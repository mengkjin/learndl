"""Read published dependency snapshots without loading model implementations."""
from __future__ import annotations

import json
from pathlib import Path

from .config import runtime_dir

__all__ = ['FILENAME', 'read_health', 'SCHEMA', 'SNAPSHOT_FILE', 'read_document', 'read_snapshot', 'snapshot_cycle']

FILENAME = 'model-update-health.json'
SCHEMA = 1
SNAPSHOT_FILE = 'model-dependency-graph.json'


def read_document(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def read_snapshot(path: Path) -> dict:
    """Validate the stored graph for both the scheduler and read-only clients."""
    value = read_document(path)
    if value.get('schema') != SCHEMA:
        return {}
    try:
        graph = value['graph']
        if (not isinstance(graph, dict) or not graph.get('revision')
                or graph.keys() - {'edges', 'names', 'builds', 'unreadable', 'revision'}
                or not isinstance(graph.get('edges', {}), dict) or not isinstance(graph.get('builds', {}), dict)
                or not isinstance(value['records']['entries'], dict) or not isinstance(value['records']['aliases'], dict)
                or not isinstance(value['cycle'], list)):
            return {}
        if not isinstance(graph['unreadable'], list) or not all(isinstance(name, str) for name in graph['unreadable']):
            return {}
    except (KeyError, TypeError, ValueError):
        return {}
    return value


def snapshot_cycle(directory: Path | None = None) -> tuple[str, list] | None:
    """Return the authoritative cycle if the monitoring projection is out of date."""
    value = read_snapshot((directory if directory is not None else runtime_dir()) / SNAPSHOT_FILE)
    return (value['graph']['revision'], value['cycle']) if value else None


def read_health(root: Path | None = None) -> dict:
    """Use the confirmed snapshot cycle when a legacy health report lacks a revision."""
    directory = root if root is not None else runtime_dir()
    health = read_document(directory / FILENAME)
    if not health.get('graph_revision') and (snapshot := snapshot_cycle(directory)):
        revision, cycle = snapshot
        if health.get('graph_revision') != revision and cycle:
            return health | {'cycle': cycle}
    return health
