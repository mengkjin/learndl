"""Share automatic update admission and publish durable model health observations."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
import time

from yaml import YAMLError

from src.proj import Logger
from src.shared.file_ops import atomic_json

from .config import installed_config, runtime_dir

__all__ = ['FILENAME', 'read_health', 'inspect_health', 'check_admission',
           'pending_updates', 'AutomaticUpdateWaiting', 'production_update', 'production_checkpoint']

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
    try:
        return json.loads(((root if root is not None else runtime_dir()) / FILENAME).read_text())
    except FileNotFoundError:
        return {}


def inspect_health(*, refresh_alerts=False):
    from src.res.model.util.hidden_source import HiddenSourceError
    from src.res.model.util.hidden_provenance import configured_sources, historical_changes
    from src.res.model.util.core import ModelPath
    from src.res.model.util.lifecycle import ModelLifecycle
    from src.res.model.util.model_update_graph import scan_graph
    from src.proj.db.io.output_lock import output_lock

    path = runtime_dir() / FILENAME
    # Concurrent scans publish in scan order so an older graph cannot clear a newer cycle.
    with output_lock(path):
        graph = scan_graph()
        cycle = graph.cycle()
        edges = [
            dict(upstream=upstream, downstream=downstream, expressions=graph.edges[downstream][upstream],
                 source_build=graph.builds[upstream], downstream_build=graph.builds[downstream])
            for upstream, downstream in zip(cycle, cycle[1:])]
        old = read_health()
        alerts = old.get('drift', [])
        unknown = old.get('unknown', [])
        if refresh_alerts:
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
        atomic_json(path, dict(cycle=edges, drift=alerts, unknown=unknown, checked_at=time.time(),
                               drift_checked_at=time.time() if refresh_alerts else old.get('drift_checked_at', 0)))
    if edges and edges != old.get('cycle'):
        Logger.error('Automatic model updates paused: ' + ' → '.join(cycle))
    return graph


def pending_updates(*, production: bool = False, non_production: bool = False) -> set[str]:
    from src.res.model.util.model_update import scan_model_updates

    pending = set()
    if production:
        from src.res.model.util.lifecycle import ModelLifecycle

        pending.update(ModelLifecycle.pending_registered_repairs())
        pending.update(plan['model'] for plan in scan_model_updates(production_only=True)
                       if plan['reason'] == 'due' or plan.get('input_issues') or not plan['target'])
    config = installed_config() or {}
    if non_production and config.get('watchdog', {}).get('jobs', {}).get('non_production_model_update', {}).get('enabled'):
        pending.update(plan['model'] for plan in scan_model_updates(automatic=True)
                       if (plan['reason'] == 'due' and plan['gap_sessions'] > 5)
                       or plan.get('input_issues') or not plan['target'])
    return pending


def check_admission(name: str, *, production: bool = False) -> None:
    graph = inspect_health()
    if cycle := graph.cycle():
        raise AutomaticUpdateWaiting('Automatic model updates paused: ' + ' → '.join(cycle))
    if graph.edges.get(name):
        waiting = graph.waiting_for(name, pending_updates(production=True, non_production=True))
        if waiting:
            raise AutomaticUpdateWaiting(f'{name} waiting for upstream updates: ' + ', '.join(sorted(waiting)))
