"""Select and run non-production alignment in the existing training worker."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .config import installed_config
from .runtime import RunStore

__all__ = ['TASK', 'enabled', 'candidate', 'execute', 'resume']

TASK = 'non_production_model_update'


def enabled() -> bool:
    return bool((installed_config() or {}).get('watchdog', {}).get('jobs', {}).get(TASK, {}).get('enabled'))


def candidate(store: RunStore, mode: str, *, selected: str | None = None) -> dict | None:
    """Offer due work only under unified admission."""
    if mode != 'unified' or not enabled():
        return None
    from src.res.model.util.model_update import scan_model_updates
    from .idle_worklist import settings
    from .recovery import exit_reason, recovery_plan

    attempts = [row for row in store.owned('idle_worklist')
                if row.get('task_kind') == TASK and row.get('started_at')]
    previous = {(row['task'], row['version']): row for row in attempts}
    last_started = {row['task']: row['started_at'] for row in attempts}
    due = []
    for plan in scan_model_updates([selected] if selected else None, automatic=True):
        name = plan['model']
        if (selected is not None and name != selected) or plan['reason'] != 'due' or plan['gap_sessions'] <= 5:
            continue
        revision = f"{plan['build']}:{plan['target']}:{plan['missing_nodes']}:{plan['missing_tests']}:{plan['pending_metrics']}"
        row = previous.get((name, revision))
        recovery = {}
        if row:
            if row.get('suppress_auto_recovery') or row.get('installation_stop'):
                continue
            if row['phase'] == 'error':
                decision = recovery_plan(store, row, settings())
                if not decision['retry']:
                    continue
                recovery = {key: decision[key] for key in ('parent_run_id', 'retry_index', 'retry_not_before')}
            elif row['phase'] != 'deferred' or exit_reason(store, row) == 'maintenance_pause':
                continue
        due.append((last_started.get(name, 0), -plan['gap_sessions'], name, revision, plan, recovery))
    if not due:
        return None
    _, _, name, revision, plan, recovery = min(due)
    return {'task': name, 'task_kind': TASK, 'version': revision, 'model_plan': plan,
            'training_priority': 'non_production', 'script_email_enabled': False, **recovery}


def execute(request: Mapping, store: RunStore) -> int:
    from src.proj import Logger
    from src.proj.util.script.result import TrainingCudaUnavailable
    from src.res.model.util.model_update import advance_model_update

    from . import training_maintenance as maintenance
    from .recovery import record, validate_recovery_request

    try:
        if request.get('parent_run_id'):
            validate_recovery_request(store, dict(request), request['task'], request['version'])
        with maintenance.model_update_entry():
            result = advance_model_update(request['model_plan'], automatic=True)
    except maintenance.TrainingPaused as pause:
        maintenance.enqueue(pause)
        maintenance.record_pause(store, request['id'])
        return 75
    except TrainingCudaUnavailable as exc:
        record(store, request['id'], script_outcome='deferred', reason=str(exc))
        return 75
    except Exception as exc:
        record(store, request['id'], script_outcome='error', error=str(exc))
        raise
    Logger.info(f"Model update {result['model']}: {result['status']} ({result.get('reason', '')})")
    record(store, request['id'], script_outcome=result['status'], reason=result.get('reason', ''))
    return 0


def resume(ticket: dict):
    from src.res.model.model_module.application.trainer import ModelTrainer
    from src.res.model.util.core import ModelPath
    from src.res.model.util.model_update import scan_model_updates
    from src.res.model.util.lifecycle import ModelLifecycle
    from src.res.model.workflow.worklist_state import AutomaticDeferred
    from src.shared.model_manifest import ModelManifest

    from . import training_maintenance as maintenance

    model = ModelPath(Path(ticket['model_path']))
    manager = ModelLifecycle(model.base)
    with manager.lock():
        plans = scan_model_updates([model.full_name], automatic=True)
        if not plans or plans[0]['target'] < ticket['end'] or plans[0]['build'] != ticket['model_build']:
            raise AutomaticDeferred('Paused model is no longer eligible for this cutoff')
        if 'node_digest' in ticket and ModelManifest.read(manager.manifest_file).artifact_digest() != ticket['node_digest']:
            raise AutomaticDeferred('Training nodes changed since the test checkpoint')
        try:
            with maintenance.continuation(ticket), maintenance.model_update_entry():
                ModelTrainer.GO(base_path=model, use_data='both', test_plot=False, html_catcher=True,
                                override={'model.end_date': ticket['end']}, preserve_saved_config=True,
                                operation='model_update')
        except maintenance.TrainingPaused as pause:
            maintenance.enqueue(pause)
            return pause
    return None
