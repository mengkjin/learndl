"""Share automatic update admission and publish durable model health observations."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import time
from collections.abc import Callable, Iterable, Iterator

from typing import TYPE_CHECKING

from yaml import YAMLError

from src.proj import Logger
from src.shared.file_ops import atomic_json

from .config import installed_config, runtime_dir

if TYPE_CHECKING:
    from src.res.model.runtime.model_update_graph import UpdateGraph

__all__ = ['FILENAME', 'read_health', 'inspect_health', 'check_admission',
           'pending_updates', 'refresh_dependencies', 'ordered_models', 'failed_upstream', 'verify_scheduled_build', 'AutomaticUpdateWaiting', 'production_update', 'production_checkpoint']

FILENAME = 'model-update-health.json'
_production: ContextVar[bool] = ContextVar('production_model_update_active', default=False)


class AutomaticUpdateWaiting(ValueError):
    """An automatic run can safely retry after its dependency is ready."""


@contextmanager
def production_update():
    token = _production.set(True)
    try:
        yield
    finally:
        _production.reset(token)


def production_checkpoint() -> None:
    if _production.get() and read_health().get('cycle'):
        from src.proj import Save

        Save.async_wait_all(raise_first_error=True, caller_name='production dependency checkpoint')
        raise AutomaticUpdateWaiting('Production update paused at a verified checkpoint for a dependency cycle')


def read_health(root: Path | None = None) -> dict:
    from .model_dependency_snapshot import snapshot_cycle

    directory = root if root is not None else runtime_dir()
    try:
        health = json.loads((directory / FILENAME).read_text())
    except (FileNotFoundError, ValueError):
        health = {}
    if not isinstance(health, dict):
        health = {}
    if not health.get('graph_revision') and (snapshot := snapshot_cycle(directory)):
        revision, cycle = snapshot
        # Prefer a confirmed cycle when an older process or interrupted publish
        # left the operational projection at a different generation.
        if health.get('graph_revision') != revision and cycle:
            return health | {'cycle': cycle}
    return health


def inspect_health(*, refresh_alerts: bool = False) -> UpdateGraph:
    from .model_dependency_snapshot import DependencySnapshotUnavailable, load_graph

    path = runtime_dir() / FILENAME
    try:
        graph = load_graph(path)
    except (DependencySnapshotUnavailable, OSError, ValueError, YAMLError) as exc:
        raise AutomaticUpdateWaiting(f'Cannot verify model dependencies: {exc}') from exc
    if refresh_alerts:
        _refresh_drift(path, graph)
    return graph


def refresh_dependencies(*, weekly: bool = False) -> UpdateGraph | None:
    """Run the operator refresh or the weekly audit against the actual model files."""
    from .model_dependency_snapshot import load_graph

    path = runtime_dir() / FILENAME
    attempt = time.time()
    try:
        graph = load_graph(path, full=True)
    except (OSError, ValueError, YAMLError) as exc:
        if not weekly:
            raise
        _record_weekly(path, attempt, error=str(exc))
        Logger.warning(f'Weekly model dependency verification failed; will retry: {exc}')
        return None
    if weekly:
        _record_weekly(path, attempt)
    return graph


def _record_weekly(path: Path, attempt: float, *, error: str = '') -> None:
    from src.proj.db.io.output_lock import output_lock

    with output_lock(path):
        health = read_health(path.parent)
        if health.get('weekly_attempt_at', 0) > attempt:
            return
        health.update(weekly_attempt_at=attempt, weekly_error=error)
        if not error:
            health['weekly_checked_at'] = time.time()
        atomic_json(path, health)


def _refresh_drift(path: Path, graph: UpdateGraph) -> None:
    from src.res.model.runtime.hidden_source import HiddenSourceError
    from src.res.model.runtime.hidden_provenance import configured_sources, historical_changes
    from src.res.model.runtime.core import ModelPath
    from src.res.model.runtime.lifecycle import ModelLifecycle
    from src.proj.db.io.output_lock import output_lock

    old = read_health(path.parent)
    started = time.monotonic()
    alerts, unknown = [], []
    for row in ModelLifecycle.registrations():
        model = ModelPath(row['name'])
        if not model.requires_fit:
            continue
        try:
            sources = configured_sources(model, phase='health')
            if sources:
                from src.shared.model_manifest import ModelManifest
                from src.shared.model_provenance import metadata_path

                changed, uncovered, matched = historical_changes(model, sources)
                build = graph.builds.get(model.full_name)
                manager = ModelLifecycle(model.base)
                evaluation_path = metadata_path(model.base, 'evaluation_manifest.json')
                evaluation = json.loads(evaluation_path.read_text()) if evaluation_path.is_file() else {}
                accepted = (manager.state.get('status') == 'ready' and evaluation.get('status') == 'passed'
                            and evaluation.get('artifacts') == ModelManifest.read(
                                manager.manifest_file).artifact_digest())
                accepted_dates = set(evaluation.get('request', {}).get('nodes', ())) if accepted else set()
                recorded = {record['node']: record for item in old.get('drift', [])
                            if item['model'] == model.full_name and item['build'] == build
                            for record in item['changes']
                            if not (int(record['node'].split(':')[1]) in accepted_dates
                                    and matched.get(record['node'])
                                    and matched[record['node']] != record.get('run_id'))}
                recorded.update((record['node'], record) for record in changed)
                changed = list(recorded.values())
                if changed:
                    alerts.append(dict(model=model.full_name, build=graph.builds.get(model.full_name),
                                       changes=changed))
                if uncovered:
                    unknown.append(dict(model=model.full_name, nodes=uncovered))
        except (OSError, ValueError, KeyError, TypeError, AssertionError, YAMLError) as exc:
            if not (isinstance(exc, HiddenSourceError) and any(i.code == 'retired' for i in exc.issues)):
                unknown.append(dict(model=model.full_name, reason=str(exc)))
            # A temporary source/read error does not erase a previously observed change.
            alerts.extend(item for item in old.get('drift', []) if item['model'] == model.full_name)
    with output_lock(path):
        current = read_health(path.parent)
        if (current.get('graph_revision') == graph.revision
                and old.get('drift_checked_at') == current.get('drift_checked_at')):
            atomic_json(path, current | dict(drift=alerts, unknown=unknown, drift_checked_at=time.time()))
    Logger.info(f'Model dependency historical input check: {time.monotonic() - started:.3f}s')


def pending_updates(*, production: bool = False, non_production: bool = False,
                    only: Iterable[str] | None = None) -> set[str]:
    from src.res.model.runtime.model_update import scan_model_updates

    pending = set()
    names = set(only) if only is not None else None
    if names == set():
        return pending
    if production:
        from src.res.model.runtime.lifecycle import ModelLifecycle

        pending.update(ModelLifecycle.pending_registered_repairs(only=names))
        from src.res.model.runtime.core import ModelPath

        registered = (names & {ModelPath(row['name']).full_name for row in ModelLifecycle.registrations()}
                      if names is not None else None)
        pending.update(plan['model'] for plan in scan_model_updates(registered, production_only=True)
                       if plan['reason'] == 'due' or plan.get('input_issues') or not plan['target'])
    config = installed_config() or {}
    if non_production and config.get('watchdog', {}).get('jobs', {}).get('non_production_model_update', {}).get('enabled'):
        pending.update(plan['model'] for plan in scan_model_updates(names, automatic=True)
                       if (plan['reason'] == 'due' and plan['gap_sessions'] > 5)
                       or plan.get('input_issues') or not plan['target'])
    return pending


def check_admission(name: str, *, production: bool = False, graph: UpdateGraph | None = None) -> None:
    graph = inspect_health() if graph is None else graph
    if cycle := graph.cycle():
        raise AutomaticUpdateWaiting('Automatic model updates paused: ' + ' → '.join(cycle))
    if name in graph.unreadable:
        raise AutomaticUpdateWaiting(f'{name} has unreadable model dependencies')
    if graph.edges.get(name):
        waiting = graph.waiting_for(name, pending_updates(production=True, non_production=True, only=graph.upstream(name)))
        if waiting:
            raise AutomaticUpdateWaiting(f'{name} waiting for upstream updates: ' + ', '.join(sorted(waiting)))


def ordered_models(names: Iterable[str], initial: UpdateGraph,
                   saving: Callable[[UpdateGraph, str], bool] | None = None,
                   *, deferred: Callable[[Iterable[str]], None] | None = None,
                   finish_upstreams: Callable[[UpdateGraph, str], None] | None = None
                   ) -> Iterator[tuple[str, str, UpdateGraph]]:
    """Reorder remaining builds, with the original key available to the caller."""
    remaining = dict.fromkeys(names)
    ordered = []
    previous_revision = None
    while remaining:
        try:
            graph = inspect_health()
        except AutomaticUpdateWaiting as exc:
            Logger.warning(str(exc))
            if deferred is not None:
                deferred(remaining)
            break
        if cycle := graph.cycle():
            Logger.warning('Automatic model updates paused: ' + ' → '.join(cycle))
            if deferred is not None:
                deferred(remaining)
            break
        if previous_revision != graph.revision:
            current: dict[str, str] = {}
            by_build: dict[str, list[str]] = {}
            for name, build in graph.builds.items():
                if build:
                    by_build.setdefault(build, []).append(name)
            for original in remaining:
                build = initial.builds.get(original)
                if build and build != graph.builds.get(original):
                    matches = by_build.get(build, [])
                    if len(matches) != 1:
                        continue
                    name = matches[0]
                elif original in graph.builds or original not in initial.builds:
                    name = original
                else:
                    continue
                if name in graph.edges or original not in initial.builds:
                    current[name] = original
            ordered = [(current[name], name) for name in graph.order(current)]
            if deferred is not None:
                deferred(remaining.keys() - set(current.values()))
            remaining = dict.fromkeys(original for original, _ in ordered)
            previous_revision = graph.revision
        if not ordered:
            break
        position = 0
        if saving is not None and saving(graph, ordered[0][1]):
            # Only bypass a waiting model when the alternative also has no
            # unfinished predecessors from this batch.
            for index, (_, name) in enumerate(ordered[1:], 1):
                if (not graph.upstream(name).intersection(item[1] for item in ordered[:index])
                        and not saving(graph, name)):
                    position = index
                    break
        if finish_upstreams is not None and saving is not None and saving(graph, ordered[position][1]):
            finish_upstreams(graph, ordered[position][1])
            # Saving can take several seconds. Recheck the graph and order
            # before removing the next model from the unstarted set.
            continue
        original, name = ordered.pop(position)
        remaining.pop(original)
        yield original, name, graph


def failed_upstream(graph: UpdateGraph, name: str, failures: set[str]) -> bool:
    """Check failed upstream names and stable build identities within a batch."""
    upstreams = graph.upstream(name)
    return bool(upstreams & failures or any(graph.builds.get(source) in failures for source in upstreams))


def verify_scheduled_build(base: Path, expected: str) -> None:
    """Verify the batch identity at the point the caller holds the model lock."""
    from src.shared.model_provenance import metadata_path, read_properties

    if expected and read_properties(metadata_path(base, 'property.jsonl')).get('build', {}).get('fingerprint') != expected:
        raise AutomaticUpdateWaiting(f'Model build changed before execution: {base.name}')
