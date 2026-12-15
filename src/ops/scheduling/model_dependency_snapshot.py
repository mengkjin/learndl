"""Publish a versioned local dependency graph and project its cycle to monitoring."""
from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
from time import monotonic, time
from uuid import uuid4

from src.proj import Const, Logger, PATH
from src.proj.db.io.output_lock import output_lock
from src.shared.file_ops import atomic_json
from src.shared.model_manifest import json_digest
from src.res.model.runtime.model_update_graph import UpdateGraph, collect_dependencies, dependency_roots, resolve_dependencies

from .config import runtime_dir
from .model_dependency_changes import change_in_progress, change_path, read_changes

__all__ = ['DependencySnapshotUnavailable', 'load_graph', 'snapshot_cycle']

SCHEMA = 1
_FILENAME = 'model-dependency-graph.json'


class DependencySnapshotUnavailable(ValueError):
    """The current dependency structure could not be verified."""


def _document(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (FileNotFoundError, ValueError):
        return {}


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
        return stat.st_ino, stat.st_mtime_ns
    except FileNotFoundError:
        return None


def _inventory() -> list:
    return [list(stamp) if (stamp := _stamp(root)) else None for root in dependency_roots()]


@lru_cache(maxsize=16)
def _read_policy(path: Path, _stamp_key: tuple[int, int]) -> dict:
    return PATH.read_yaml(path)


def _policy() -> str:
    strategy, preference = PATH.conf / 'strategy/model.yaml', PATH.conf / 'preference/model.yaml'
    files = (strategy, preference, PATH.conf / 'model/retired_builds.json',
             PATH.conf / 'model/default/required.yaml', PATH.conf / 'model/default/optional.yaml')
    strategies, updates = Const.Model.strategies, Const.Model.non_production_updates
    strategy_stamp, preference_stamp = _stamp(strategy), _stamp(preference)
    if ((strategy_stamp and _read_policy(strategy, strategy_stamp) != strategies)
            or (preference_stamp and _read_policy(preference, preference_stamp).get('non_production_updates') != updates)):
        raise DependencySnapshotUnavailable('Model policy changed after process startup')
    return json_digest([strategies, updates, [_stamp(path) for path in files]])


def _read_snapshot(path: Path) -> tuple[dict, UpdateGraph | None]:
    value = _document(path)
    if value.get('schema') == SCHEMA:
        try:
            data = dict(value['graph'])
            data['unreadable'] = set(data['unreadable'])
            graph = UpdateGraph(**data)
            if (not graph.revision or not isinstance(value['records']['entries'], dict)
                    or not isinstance(value['records']['aliases'], dict) or not isinstance(value['cycle'], list)
                    or not isinstance(graph.edges, dict) or not isinstance(graph.builds, dict)):
                raise ValueError('Invalid dependency snapshot')
            return value, graph
        except (KeyError, TypeError, ValueError):
            pass
    return {}, None


def snapshot_cycle(directory: Path | None = None) -> tuple[str, list] | None:
    """Return the authoritative cycle if the monitoring projection is out of date."""
    value, graph = _read_snapshot((directory if directory is not None else runtime_dir()) / _FILENAME)
    return (graph.revision, value['cycle']) if graph is not None else None


def _cycle_edges(graph: UpdateGraph) -> list[dict]:
    cycle = graph.cycle()
    return [dict(upstream=source, downstream=target, expressions=graph.edges[target][source],
                 source_build=graph.builds[source], downstream_build=graph.builds[target])
            for source, target in zip(cycle, cycle[1:])]


def load_graph(health_path: Path, *, full: bool = False) -> UpdateGraph:
    """Read without a writer lock. Publish only if the source observation still wins."""
    path, journal = health_path.with_name(_FILENAME), change_path()
    started = monotonic()
    for _ in range(3):
        previous, graph = _read_snapshot(path)
        changes = read_changes(journal)
        policy, inventory = _policy(), _inventory()
        health = _document(health_path)
        same_policy = graph is not None and previous.get('policy') == policy
        same_inventory = graph is not None and previous.get('inventory') == inventory
        same_projection = graph is not None and health.get('graph_revision') == graph.revision
        if not full and same_policy and same_inventory and same_projection and not changes and graph is not None:
            return graph
        if any(change_in_progress(row) for row in changes.values()):
            raise DependencySnapshotUnavailable('Waiting for model dependency changes to finish')
        changed = {name for row in changes.values() for name in row['paths']}
        rebuild = full or not same_policy or not same_projection
        try:
            records = collect_dependencies(None if rebuild else previous['records']['entries'],
                                           changed=changed, discover=not same_inventory)
            revision = graph.revision if graph is not None and records == previous['records'] and same_policy else uuid4().hex
            updated = resolve_dependencies(records, revision=revision)
            edges = _cycle_edges(updated)
            # An incomplete observation cannot establish that a previously confirmed cycle was repaired.
            old_cycle = health.get('cycle') or previous.get('cycle', [])
            unreadable_builds = {updated.builds.get(name) for name in updated.unreadable} - {None, ''}
            if not edges and old_cycle and any(
                    item[side] in updated.unreadable or item.get(build_key) in unreadable_builds
                    for item in old_cycle for side, build_key in (('upstream', 'source_build'),
                                                                  ('downstream', 'downstream_build'))):
                raise DependencySnapshotUnavailable('Cannot verify repair of the recorded dependency cycle')
        except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
            raise DependencySnapshotUnavailable(str(exc)) from exc
        scan_seconds = monotonic() - started
        # Old releases serialize writes to the health projection with this lock.
        locking = monotonic()
        with output_lock(health_path), output_lock(journal):
            locked = monotonic()
            current, _ = _read_snapshot(path)
            latest_health = _document(health_path)
            if (current != previous or changes != read_changes(journal)
                    or policy != _policy() or inventory != _inventory()
                    or latest_health.get('graph_revision') != health.get('graph_revision')
                    or (not same_projection and latest_health.get('checked_at') != health.get('checked_at'))):
                continue
            graph_data = asdict(updated)
            graph_data['unreadable'] = sorted(updated.unreadable)
            atomic_json(health_path, latest_health | dict(cycle=edges, checked_at=time(),
                                                        graph_revision=updated.revision))
            atomic_json(path, dict(schema=SCHEMA, policy=policy, inventory=inventory, records=records,
                                   graph=graph_data, cycle=edges, publication=uuid4().hex))
            if changes:
                atomic_json(journal, {})
        Logger.info(f'Model dependency graph {"full" if rebuild else "incremental"} refresh: '
                    f'{len(records["entries"])} models, scan {scan_seconds:.3f}s, '
                    f'wait for locks {locked - locking:.3f}s, publish {monotonic() - locked:.3f}s')
        if edges and edges != old_cycle:
            Logger.error('Automatic model updates paused: ' + ' → '.join(updated.cycle()))
        return updated
    raise DependencySnapshotUnavailable('Model dependencies changed during refresh; retry the check')
