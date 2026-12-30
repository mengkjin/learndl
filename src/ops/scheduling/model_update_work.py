"""Run selected model alignment and schedule non-production updates."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from .config import installed_config
from .run_store import RunStore
from src.shared.model_update_activity import AutomaticUpdateWaiting, MODEL_UPDATE, is_model_update

if TYPE_CHECKING:
    from src.res.model.workflow.model_update import ModelUpdate

__all__ = ['advance_model_update', 'TASK', 'enabled', 'candidate', 'execute', 'resume']

TASK = MODEL_UPDATE


def enabled() -> bool:
    return bool((installed_config() or {}).get('watchdog', {}).get('jobs', {}).get(TASK, {}).get('enabled'))


def candidate(store: RunStore, mode: str, *, selected: str | None = None) -> dict | None:
    """Offer due work only under unified admission."""
    if mode != 'unified' or not enabled():
        return None
    from src.res.model.workflow.model_update import scan_model_updates
    from .idle_worklist import settings
    from .recovery import exit_reason, recovery_plan
    from .model_update_health import inspect_health, pending_updates
    from .model_update_candidates import CandidateChecks
    from .training_maintenance import held_rollback_builds

    held_builds = held_rollback_builds()
    runs = store.owned('idle_worklist')
    attempts = [row for row in runs if row.get('task_kind') == TASK and row.get('started_at')]
    previous = {(row['task'], row['version']): row for row in attempts}
    last_started = {row['task']: row['started_at'] for row in attempts}
    from . import model_update_notifications as notices

    latest_by_build = {}
    for row in sorted(runs, key=lambda item: item.get('started_at') or 0):
        if not is_model_update(row) or not row.get('model_update_work_id') or not row.get('started_at'):
            continue
        build = (row.get('model_plan') or {}).get('build') or row.get('model_update_build')
        if build:
            latest_by_build[build] = row
    try:
        graph = inspect_health()
    except AutomaticUpdateWaiting:
        return None
    if graph.cycle():
        return None
    inventory = None if selected is not None else CandidateChecks(store, graph.revision, runs)
    if inventory is not None:
        plans, checked = inventory.checks(scan_model_updates)
    else:
        assert selected is not None
        plans, checked = scan_model_updates([selected], automatic=True), []
    while True:
        pending = {plan['model'] for plan in plans if plan.get('input_issues') or not plan['target']
                   or plan['build'] in held_builds or (plan['reason'] == 'due' and plan['gap_sessions'] > 5)}
        related = set().union(*(graph.upstream(name) for name in pending))
        if related:
            pending.update(pending_updates(production=True, non_production=selected is not None, only=related))
        observations = plans if selected is not None else checked
        for plan in observations:
            notices.record_input_issues(store, dict(plan))
        notices.resolve_inputs(
            store, [plan['build'] for plan in observations
                    if plan['build'] and plan['target'] and not plan.get('input_issues')],
            verified_checkpoints=tuple(plan['build'] or plan['model'] for plan in observations
                                       if plan.get('resume_verified')))
        due = []
        inspection_failed = any(not plan['target'] for plan in plans)
        retry_waiting = False
        for plan in plans:
            name = plan['model']
            if plan['build'] in held_builds:
                retry_waiting = True
                continue
            if (selected is not None and name != selected) or plan['reason'] != 'due' or plan['gap_sessions'] <= 5:
                continue
            if graph.waiting_for(name, pending):
                retry_waiting = True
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
                        retry_waiting |= 'retry_not_before' in decision
                        continue
                    recovery = {key: decision[key] for key in ('parent_run_id', 'retry_index', 'retry_not_before')}
                elif row['phase'] != 'deferred' or exit_reason(store, row) == 'maintenance_pause':
                    continue
            due.append((bool(graph.edges.get(name)), last_started.get(name, 0), -plan['gap_sessions'], name, revision, plan, recovery))
        if due:
            break
        if inventory is not None and not inspection_failed and not retry_waiting:
            if inventory.needs_completion_check() and notices.has_success_tail(store):
                plans, checked = inventory.complete_check(scan_model_updates)
                inventory.mark_completion_checked()
                continue
            notices.scan_finished(store)
            inventory.mark_drained()
        return None
    _, _, _, name, revision, plan, recovery = min(due)
    last = latest_by_build.get(plan['build'], {})
    if (last.get('phase') in {'deferred', 'error', 'killed'} and not last.get('suppress_auto_recovery')
            and not last.get('operator_stop') and not last.get('installation_stop')):
        recovery['model_update_work_id'] = last['model_update_work_id']
    return {'task': name, 'task_kind': TASK, 'version': revision, 'model_plan': plan,
            'training_priority': 'non_production', 'script_email_enabled': False, **recovery}


def execute(request: Mapping, store: RunStore) -> int:
    from src.proj import Logger
    from src.proj.util.script.result import TrainingCudaUnavailable
    from src.res.model.lifecycle.hidden_source import HiddenSourceError

    from . import model_update_notifications as notices, training_maintenance as maintenance
    from .recovery import record, validate_recovery_request
    from .model_update_health import check_admission

    try:
        if request.get('parent_run_id'):
            validate_recovery_request(store, dict(request), request['task'], request['version'])
        if request['model_plan'].get('build') in maintenance.held_rollback_builds():
            raise AutomaticUpdateWaiting('Training build is held after a data rollback')
        check_admission(request['model_plan']['model'])
        with notices.collect(store, dict(request)), maintenance.model_update_entry():
            result = advance_model_update(request['model_plan'], automatic=True)
    except maintenance.TrainingPaused as pause:
        maintenance.enqueue(pause)
        maintenance.record_pause(store, request['id'])
        return 75
    except (TrainingCudaUnavailable, AutomaticUpdateWaiting) as exc:
        record(store, request['id'], script_outcome='deferred', reason=str(exc))
        return 75
    except HiddenSourceError as exc:
        retryable = all(issue.retryable for issue in exc.issues)
        record(store, request['id'], script_outcome='deferred' if retryable else 'blocked',
               reason=str(exc), input_issues=exc.payload())
        return 75
    except Exception as exc:
        record(store, request['id'], script_outcome='error', error=f'{type(exc).__name__}: {exc}')
        raise
    Logger.info(f"Model update {result['model']}: {result['status']} ({result.get('reason', '')})")
    details = {'input_issues': result['input_issues']} if result.get('input_issues') else {}
    if result['status'] == 'blocked':
        record(store, request['id'], script_outcome='blocked', reason=result['reason'], **details)
        return 75
    record(store, request['id'], script_outcome=result['status'], reason=result.get('reason', ''), **details)
    return 0


def resume(ticket: dict):
    from src.res.model.training.trainer import ModelTrainer
    from src.res.model.core.model_path import ModelPath
    from src.res.model.lifecycle.hidden_source import HiddenSourceIssue, HiddenSourceError
    from src.res.model.workflow.model_update import scan_model_updates
    from src.res.model.lifecycle.manager import ModelLifecycle
    from .worklist_state import AutomaticDeferred
    from src.shared.model_manifest import ModelManifest

    from . import training_maintenance as maintenance

    model = ModelPath(Path(ticket['model_path']))
    from .model_update_health import check_admission

    check_admission(model.full_name)
    manager = ModelLifecycle(model.base)
    with manager.lock():
        plans = scan_model_updates([model.full_name], automatic=True)
        if plans and not plans[0]['target']:
            raise AutomaticUpdateWaiting(plans[0]['reason'])
        if not plans or plans[0]['build'] != ticket['model_build']:
            raise AutomaticDeferred('Paused model build is no longer present')
        if issues := plans[0].get('input_issues'):
            raise HiddenSourceError(*(HiddenSourceIssue(**item) for item in issues))
        if plans[0]['target'] < ticket['end']:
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


def advance_model_update(plan: ModelUpdate, *, target: int | None = None,
                         automatic: bool = False, test_plot: bool = False,
                         test_only: bool = False) -> dict:
    """Recheck the selected build under its lock, then advance only due work."""
    from src.res.model.core.model_path import ModelPath
    from src.res.model.lifecycle.manager import ModelLifecycle
    from src.res.model.workflow.model_update import scan_model_updates
    from . import training_scheduler
    from .cuda_admission import require_training_cuda
    from src.proj import MACHINE
    from src.res.model.training.trainer import ModelTrainer

    if not plan['target']:
        return plan | {'status': 'failed'}
    if plan.get('input_issues'):
        return plan | {'status': 'blocked'}
    model = ModelPath(plan['model'])
    manager = ModelLifecycle(model.base)
    kind = 'production' if plan['production'] else 'non_production' if automatic else 'manual'

    def fail_scan(_name, error):
        raise error

    with training_scheduler.admit(kind, model.full_name), manager.lock():
        plans = scan_model_updates([model.full_name], target=target, automatic=automatic, on_error=fail_scan)
        if not plans:
            return {'model': model.full_name, 'status': 'skipped', 'reason': 'model no longer eligible'}
        current = plans[0]
        cutoff = 5 if automatic else 0
        if current['build'] != plan['build'] or current['production'] != plan['production']:
            return current | {'status': 'skipped', 'reason': 'build changed'}
        if current.get('input_issues'):
            return current | {'status': 'blocked'}
        if current['reason'] != 'due' or current['gap_sessions'] <= cutoff:
            return current | {'status': 'skipped'}
        if test_only and current['missing_nodes']:
            return current | {'status': 'skipped', 'reason': 'training now required'}
        end = current['ready_through']
        nodes_due = any(node <= end for node in current['missing_nodes'])
        if current['production'] and nodes_due:
            requests = ModelLifecycle.inspect_registered(only=model.full_name, end_override=end, on_error=fail_scan)
            if requests:
                changed = manager.repair(requests[0], ModelTrainer.GO)
                return current | {'status': 'success' if changed else 'skipped'}
            return current | {'status': 'skipped', 'reason': 'production repair has no executable request'}

        stage = 0 if nodes_due else 2
        if stage == 0 and MACHINE.cuda_server:
            require_training_cuda()
        ModelTrainer.GO(base_path=model, stage=stage, resume=1, selection=0, use_data='both',
                        short_test=model.is_short_test, start=current.get('training_start'),
                        end=end, override={'model.end_date': end},
                        preserve_saved_config=True, test_plot=current['production'] and test_plot,
                        html_catcher=True, operation='model_update')
        return current | {'status': 'success'}
