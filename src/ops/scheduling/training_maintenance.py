"""Maintenance requests and durable continuations for checkpoint-aware training."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
import os
from pathlib import Path
import sys
import time
from typing import Literal, TYPE_CHECKING
import uuid

from src.shared.file_ops import atomic_json
from src.shared.model_provenance import metadata_path
from .config import installed_config, resolve_entrypoint, runtime_dir

if TYPE_CHECKING:
    from .rollback_control import RollbackRequest

__all__ = [
    'TASK', 'ENTRIES', 'TrainingPaused', 'available', 'publish_request', 'maintenance_request',
    'worklist_entry', 'remote_worklist_active', 'continuation', 'checkpointed_script', 'checkpoint_group', 'checkpoint',
    'enqueue', 'candidate', 'cancel', 'record_pause', 'configure_resume', 'validate_checkpoint', 'model_update_entry',
    'allows_empty_fit_resume',
    'validate_active_checkpoint', 'previous_training_run', 'validate_remaining_nodes', 'execute',
    'quarantine_rollback_checkpoints', 'held_rollback_builds',
    'promotion_entry', 'candidates',
]

TASK = 'maintenance_resume'
ENTRIES = {'model': 'train_model', 'schedule': 'schedule_model'}
_entry: ContextVar[str | None] = ContextVar('maintenance_training_entry', default=None)
_worklist: ContextVar[dict | None] = ContextVar('maintenance_training_worklist', default=None)
_resume: ContextVar[dict | None] = ContextVar('maintenance_training_resume', default=None)
_promotion: ContextVar[dict | None] = ContextVar('maintenance_promotion', default=None)
_model_update: ContextVar[bool] = ContextVar('maintenance_model_update', default=False)


class TrainingPaused(BaseException):
    """Unwind the fit pipeline and ScriptTool without completing the training."""

    def __init__(self, ticket):
        self.ticket = ticket
        super().__init__(f'Training paused for {ticket["maintenance"]["kind"]}')


def available():
    config = installed_config() or {}
    jobs = config.get('watchdog', {}).get('jobs', {})
    return sys.platform == 'linux' and config.get('scheduler_version', 1) >= 3 and (
        config.get('training_maintenance') or any(jobs.get(name, {}).get('enabled')
                                                  for name in ('idle_worklist', 'rl_experiment')))


def publish_request(kind, identity=None, *, directory=None, interval=60, until=None):
    """Called by the maintenance worker after its normal validation."""
    path = (directory or runtime_dir()) / f'training-{kind}-request.json'
    if identity is None:
        path.unlink(missing_ok=True)
    else:
        expires = time.time() + max(180, interval * 3)
        atomic_json(path, {'kind': kind, 'id': identity, 'expires_at': min(expires, until) if until else expires})


def maintenance_request(group):
    from . import install_request
    from .runtime import boot_id
    from .task_pause import paused

    from .rollback_control import request as rollback_request, ROLLBACK_GROUPS

    if group in ROLLBACK_GROUPS and (rollback := rollback_request()) is not None:
        return {'kind': 'data_rollback', 'id': rollback.id}
    row = install_request.current()
    impact = row.get('admission_plan', {}).get('impact', {})
    groups = row.get('groups')
    if (row.get('phase') == 'waiting' and not row.get('force') and row.get('boot_id') == boot_id()
            and row.get('expires_at', 0) > time.time()
            and impact.get('mode', 'exclusive') == 'exclusive'
            and (groups is None or group in groups)):
        return {'kind': 'installation', 'id': row['id']}
    if not paused(scope='system'):
        for kind in ('patch', 'git'):
            try:
                request = json.loads((runtime_dir() / f'training-{kind}-request.json').read_text())
                if request['expires_at'] > time.time():
                    return request
            except FileNotFoundError:
                continue
    from src.proj.util.script.fit_lock import FitLock
    if FitLock.production_requested():
        return {'kind': 'production_model_update', 'id': 'production-fit'}
    return None


@contextmanager
def worklist_entry(details):
    token = _worklist.set(details)
    try:
        yield
    finally:
        _worklist.reset(token)


def remote_worklist_active() -> bool:
    """Include recovery of a signed request after a scheduler restart."""
    details = _worklist.get() or (_resume.get() or {}).get('worklist') or {}
    marker = details.get('revisions', {}).get('training_request', {})
    return 'remote' in marker


@contextmanager
def continuation(ticket):
    token = _resume.set(ticket)
    try:
        yield
    finally:
        _resume.reset(token)


@contextmanager
def model_update_entry():
    from src.proj.db.io.async_saver import AsyncSaver

    token = _model_update.set(True)
    try:
        with AsyncSaver.verified_writes():
            yield
    finally:
        _model_update.reset(token)


@contextmanager
def promotion_entry(plan):
    token = _promotion.set(plan)
    try:
        yield
    finally:
        _promotion.reset(token)


def checkpointed_script(kind):
    """Register only standard training entry points. A batch owns its own exit."""
    def decorate[**P, R](func: Callable[P, R]) -> Callable[P, R | TrainingPaused]:
        @wraps(func)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R | TrainingPaused:
            token = _entry.set(kind)
            try:
                return func(*args, **kwargs)
            except TrainingPaused as pause:
                if _worklist.get() is not None or _resume.get() is not None:
                    raise
                enqueue(pause)
                return pause
            finally:
                _entry.reset(token)
        return wrapped
    return decorate


def checkpoint_group():
    """Only explicit CLI entries and the managed worklist can hand off a fit."""
    from . import training_scheduler

    admission = training_scheduler.current()
    if _model_update.get() and admission and admission['mode'] == 'unified':
        return 'research'
    if _promotion.get() is not None and admission and admission['mode'] == 'unified':
        return 'research'
    if _entry.get() is None or not available() or os.environ.get('LEARNDL_AUTOFIX_ID'):
        return None
    managed = os.environ.get('LEARNDL_MANAGED_RUN')
    if managed and _worklist.get() is None and _resume.get() is None:
        return None
    return 'research' if managed else 'manual'


def checkpoint(trainer, *, testing: bool = False,
               after_stage: Literal['setup', 'data', 'fit'] | None = None):
    from . import training_scheduler

    if _model_update.get():
        from .model_update_health import read_health

        cycle = bool(read_health().get('cycle'))
    else:
        cycle = False
    from .model_update_health import production_checkpoint
    production_checkpoint()
    group = checkpoint_group() or ('research' if cycle else None)
    if group is None or (testing and (not _model_update.get() or 'fit' in trainer.queue_of_stages
                                      or trainer.record.retrained_models or trainer.record.test_predictions_purged)):
        return
    kind, worklist = _entry.get(), _worklist.get()
    managed = os.environ.get('LEARNDL_MANAGED_RUN')
    from src.proj import Save
    from src.ops.artifact_exchange.research import CURRENT_TASK
    from src.res.model.lifecycle.manager import ModelLifecycle
    from src.res.model.lifecycle.state import _checksum

    config = trainer.config
    if config.module_type not in ('nn', 'boost') or config.is_null_model:
        return
    from . import research_pause

    priority_request = training_scheduler.pause_request()
    request = ({'kind': 'model_dependency_cycle', 'id': 'model_dependency_cycle'} if cycle
               else maintenance_request(group) or priority_request or research_pause.checkpoint_request())
    if request is None:
        return
    research = request['kind'] == 'research_pause'
    if research and not research_pause.mark_saving(request):
        return
    try:
        Save.async_wait_all(raise_first_error=True, caller_name='maintenance checkpoint')
    except Exception:
        # Waiting consumes the failed Future. A later flush cannot rediscover it.
        if research:
            research_pause.mark_saving(request, 'save_failed')
        raise
    manager = ModelLifecycle(config.base_path.base)
    prior = _resume.get() or {}
    early = after_stage in ('setup', 'data')
    completed = list(prior.get('completed', [])) if early else []
    files = dict(prior.get('weights', {})) if early else {}
    if early:
        node = prior.get('node')
    elif after_stage == 'fit':
        dates = trainer.data.model_date_list
        node = [int(dates[-1]), int(config.model_num_list[-1])] if len(dates) else None
    else:
        node = [int(trainer.model_date), int(trainer.model_num)]
    if not early and not testing and node is not None:
        required = manager.required_weights(config)
        for fitted_date in trainer.data.model_date_list:
            for fitted_number in config.model_num_list:
                if (fitted_date, fitted_number) > tuple(node):
                    break
                completed.append([int(fitted_date), int(fitted_number)])
                for submodel in config.submodels:
                    weights = manager.weights(fitted_number, fitted_date, submodel)
                    if not required.issubset(weights):
                        if research:
                            research_pause.mark_saving(request, 'save_failed')
                            trainer.logger.warning('Research checkpoint weights incomplete; keeping the running task')
                            return
                        raise ValueError(f'Incomplete maintenance checkpoint: {fitted_date}/{fitted_number}/{submodel}')
                    files.update({f'archive/{fitted_number}/{fitted_date}/{submodel}/{name}': digest
                                  for name, digest in weights.items()})
    run = trainer.training_run
    if not research and not testing and after_stage is None:
        trainer.record.purge_retrained_model_preds()
    task = CURRENT_TASK.get()
    ticket = {
        'id': run.run_id, 'entry': kind, 'managed_parent': managed, 'worklist': worklist,
        'maintenance': request, 'model_path': str(manager.base.absolute()), 'weights': files,
        'node': node, 'completed': completed, 'created_at': time.time(),
        'retrained': [[int(d), int(n)] for d, n in trainer.record.retrained_models],
        'config_files': {str(path.relative_to(manager.base)): _checksum(path)
                         for path in {*config.base_path.conf().glob('*.yaml'), manager.file}
                         if path.is_file()
                         if _promotion.get() is None or path.name != 'lifecycle.yaml'},
        'start': config.beg_date, 'end': config.end_date,
        'stage': (0 if 'test' in config.queue_of_stages else 1) if 'fit' in config.queue_of_stages else 2,
        'short_test': config.short_test,
        'email': task.email if task is not None else True,
        'schedule_name': worklist['reference'] if worklist else (
            config.model_config.schedule_name or (_resume.get() or {}).get('schedule_name')),
    }
    if after_stage is not None:
        ticket['after_stage'] = after_stage
    if early and not completed and 'fit' in config.queue_of_stages and (
            prior.get('allow_empty_fit') or not config.is_resuming):
        ticket['allow_empty_fit'] = True
    if task is not None and task.kwargs.get('mail_sync') is not None:
        ticket['mail_sync'] = task.kwargs['mail_sync']
    admission = training_scheduler.current()
    if admission and (admission['mode'] == 'unified' or (_resume.get() or {}).get('training_priority')):
        ticket['training_priority'] = admission['kind']
        ticket['training_requested_at'] = admission['requested_at']
        ticket['training_resource'] = admission['resource']
    if promotion := _promotion.get():
        ticket.update(entry='promotion', promotion_request=promotion, email=False)
    if _model_update.get():
        from src.shared.model_provenance import read_properties

        build = read_properties(metadata_path(manager.base, 'property.jsonl'))['build']
        ticket.update(entry='model_update', email=False, model_build=build['fingerprint'])
        if after_stage == 'fit' and 'test' in config.queue_of_stages:
            ticket['stage'] = 2
        if early and 'node_digest' in prior:
            ticket['node_digest'] = prior['node_digest']
        if testing:
            from src.shared.model_manifest import ModelManifest

            ticket.update(stage=2, retrained=[])
            ticket['node_digest'] = ModelManifest.read(manager.manifest_file).artifact_digest()
            for folder in (trainer.record.folder_preds, trainer.record.folder_avg_preds):
                for path in folder.glob('*.feather'):
                    files[path.relative_to(manager.base).as_posix()] = _checksum(path)
    if research:
        try:
            if not research_pause.commit_checkpoint(request, lambda: _save_ticket(ticket, ready=False)):
                return
        except (OSError, ValueError):
            research_pause.mark_saving(request, 'save_failed')
            trainer.logger.warning('Research resume ticket could not be recorded; keeping the running task')
            return
        if not testing and after_stage is None:
            trainer.record.purge_retrained_model_preds()
    else:
        _save_ticket(ticket, ready=False)
    point = after_stage if after_stage is not None else f'{node[0]}/{node[1]}' if node is not None else 'setup'
    trainer.logger.note(f'Paused after {point} for {request["kind"]}. Resume ID: {run.run_id}')
    raise TrainingPaused(ticket)


def enqueue(pause):
    """Publish only after the trainer and the script recorder have unwound."""
    _save_ticket(pause.ticket, ready=True)


def _save_ticket(ticket, *, ready):
    atomic_json(runtime_dir() / 'maintenance-resumes' / f'{ticket["id"]}.json', dict(ticket, ready=ready))


def quarantine_rollback_checkpoints(rollback: RollbackRequest) -> None:
    """Retain checkpoints that may have consumed invalidated inputs for operator inspection."""
    from src.ops.console import logger

    folder = runtime_dir() / 'maintenance-resumes'
    for path in sorted(folder.glob('*.json')):
        ticket = json.loads(path.read_text())
        if ticket.get('blocked_by_data_rollback'):
            continue
        end = ticket.get('end')
        if type(end) is int and 19000101 <= end < rollback.window.derived_start:
            continue
        # A fresh run paused before fitting has neither trained weights nor
        # evaluation output. It will read rebuilt inputs when it resumes.
        if (ticket.get('allow_empty_fit') and ticket.get('after_stage') in ('setup', 'data')
                and ticket.get('stage') in (0, 1) and not ticket['weights'] and not ticket['completed']):
            continue
        atomic_json(path, dict(ticket, blocked_by_data_rollback=rollback.id))
        logger.warning('Training checkpoint %s held for rollback %s; saved data may overlap the correction',
                       path.stem, rollback.id)


def held_rollback_builds() -> set[str]:
    """Block rediscovery of a build whose checkpoint cannot be reused."""
    builds: set[str] = set()
    for path in (runtime_dir() / 'maintenance-resumes').glob('*.json'):
        ticket = json.loads(path.read_text())
        if ticket.get('blocked_by_data_rollback') and ticket.get('entry') == 'model_update':
            builds.add(ticket['model_build'])
    return builds


def _parent_released(store, ticket):
    if parent_id := ticket.get('managed_parent'):
        from .recovery import RECOVERABLE_EXITS, exit_reason

        parent = store.get(parent_id)
        if parent.get('phase') in {'starting', 'running', 'terminating', 'finalizing'}:
            return False
        if not parent or parent.get('suppress_auto_recovery') or 'term_at' in parent:
            return False
        outcome = exit_reason(store, parent)
        return (parent.get('returncode') == 75 or outcome == 'maintenance_pause'
                or bool(ticket.get('training_priority') and outcome in RECOVERABLE_EXITS))
    # A direct CLI call can return to a live menu. Only the synchronous script
    # scope needs to have exited, which is what publication above acknowledges.
    return True


def _update_ticket_model(ticket):
    from src.res.model.core.model_path import ModelPath

    return ModelPath(Path(ticket['model_path']))


def candidates(store):
    from .idle_worklist import OWNER, settings, version
    from .recovery import evidence, recovery_plan
    from .model_update_health import read_health

    folder = runtime_dir() / 'maintenance-resumes'
    attempts = None
    for path in sorted(folder.glob('*.json'), key=lambda path: (path.stat().st_mtime_ns, path.name)):
        ticket = json.loads(path.read_text())
        if ticket.get('blocked_by_data_rollback'):
            continue
        if not ticket['ready'] and (ticket.get('maintenance', {}).get('kind') == 'research_pause'
                                    or not (ticket.get('training_priority') and ticket.get('managed_parent'))):
            continue
        if not _parent_released(store, ticket):
            continue
        identity = ticket['id']
        existing = store.get(identity)
        model = None
        if ticket.get('entry') == 'model_update' and ticket.get('training_priority') == 'non_production':
            from src.res.model.workflow.model_update import automatic_model_eligible

            if read_health().get('cycle'):
                continue
            model = _update_ticket_model(ticket)
            eligible = automatic_model_eligible(model)
            if eligible is None:
                continue
            if not eligible:
                # A previously queued retry can have a different managed ID from its ticket.
                if attempts is None:
                    attempts = store.owned(OWNER)
                cancellation = dict(owner=OWNER, task_kind=TASK, phase='cancelled',
                                    task=model.full_name, training_priority='non_production',
                                    suppress_auto_recovery=True, finished_at=time.time(),
                                    result_reason='Automatic update eligibility changed')
                for prior in attempts:
                    if (prior.get('resume_ticket_id') == identity and prior['id'] != identity
                            and prior['phase'] in {'queued', 'deferred'} and not prior.get('started_at')):
                        store.put(prior | cancellation)
                if not existing or (existing['phase'] in {'queued', 'deferred'} and not existing.get('started_at')):
                    store.put(dict(existing, id=identity, **cancellation))
                continue
            if existing.get('phase') == 'cancelled':
                continue
        if ticket.get('training_priority'):
            if attempts is None:
                attempts = store.owned(OWNER)
            latest = next((run for run in reversed(attempts) if run.get('resume_ticket_id') == identity), None)
            existing = latest or existing
        retry = {}
        if existing:
            if existing['phase'] == 'deferred' and not existing.get('started_at'):
                identity = existing['id']
                retry = {key: existing[key] for key in ('parent_run_id', 'retry_index', 'retry_not_before') if key in existing}
            elif (model is not None and existing['phase'] == 'deferred'
                  and evidence(store, existing['id']).get('script_outcome') == 'waiting_for_model_input'):
                if existing.get('finished_at', 0) + 60 > time.time():
                    continue
                identity = uuid.uuid5(uuid.NAMESPACE_URL, f'model-input-resume:{ticket["id"]}:{existing["id"]}').hex
            elif ticket.get('training_priority') and existing['phase'] == 'error':
                decision = recovery_plan(store, existing, settings())
                if not decision['retry']:
                    continue
                retry = {key: decision[key] for key in ('parent_run_id', 'retry_index', 'retry_not_before')}
                identity = uuid.uuid5(uuid.NAMESPACE_URL, f'training-resume:{ticket["id"]}:{existing["id"]}').hex
            else:
                continue
        worklist = ticket['worklist']
        from .research_pause import blocks_kind

        research_kind = ticket.get('training_priority', 'idle' if worklist and worklist.get(
            'automatic_source', bool(ticket.get('managed_parent'))) else 'manual')
        if blocks_kind(research_kind):
            continue
        parent = store.get(ticket['managed_parent']) if ticket['managed_parent'] else {}
        promotion = ticket.get('promotion_request')
        automatic = worklist and worklist.get('automatic_source', bool(ticket.get('managed_parent')))
        yield {'id': identity, 'task_kind': TASK,
               'task': f'promotion:{promotion["name"]}' if promotion else (
                   worklist['name'] if worklist else ticket['schedule_name'] or Path(ticket['model_path']).name),
               'schedule_reference': ticket['schedule_name'],
               'version': version(worklist['revisions']) if worklist else ticket['id'],
               'revisions': worklist['revisions'] if worklist else {},
               'training_priority': ticket.get('training_priority', 'promotion' if promotion else 'idle' if automatic else 'manual'),
               'training_requested_at': ticket.get('training_requested_at', ticket.get('created_at', path.stat().st_mtime)),
               'training_resource': ticket.get('training_resource', 'all'),
               'retry_index': parent.get('retry_index', 0), 'no_email': not ticket['email'] and not promotion,
               **({'resume_ticket_id': ticket['id']} if ticket.get('training_priority') else {}),
               **retry,
               **({'script_email_enabled': False} if promotion else {}),
               **({'model_update_work_id': parent.get('model_update_work_id') or parent.get('id') or identity,
                   'model_update_model': model.full_name, 'model_update_build': ticket.get('model_build')}
                  if model is not None else {})}


def candidate(store, *, unified=False, omit=frozenset(), include_updates=True):
    waiting = candidates(store)
    if not include_updates:
        waiting = (row for row in waiting if not row.get('model_update_model'))
    if omit:
        waiting = (row for row in waiting if row.get('resume_ticket_id', row['id']) not in omit)
    if not unified:
        return next(waiting, None)
    from .training_scheduler import PRIORITY
    return min(waiting, key=lambda row: (PRIORITY[row['training_priority']], row['training_requested_at'], row['id']),
               default=None)


def cancel(store, ticket_id):
    from .idle_worklist import OWNER, queue_lock

    if len(ticket_id) != 32 or any(c not in '0123456789abcdef' for c in ticket_id):
        raise ValueError('Expected a maintenance resume ID')
    with queue_lock():
        path = runtime_dir() / 'maintenance-resumes' / f'{ticket_id}.json'
        ticket = json.loads(path.read_text())
        run = store.get(ticket_id)
        if not ticket['ready'] or (run and (run.get('started_at') or run['phase'] == 'cancelled')):
            raise ValueError('Maintenance continuation is no longer waiting')
        store.put(dict(run, id=ticket_id, owner=OWNER, task_kind=TASK, phase='cancelled',
                       task=(ticket['worklist'] or {}).get('name') or Path(ticket['model_path']).name,
                       suppress_auto_recovery=True, finished_at=time.time()))


def record_pause(store, run_id):
    from .recovery import record
    record(store, run_id, script_outcome='maintenance_paused')


def configure_resume(config_kwargs, model_kwargs):
    ticket = _resume.get()
    if ticket is None:
        return
    validate_checkpoint(ticket, 'config_files')
    # Archive YAMLs own the resumed configuration. Worklist versions were
    # checked separately; no current schedule can override the saved options.
    config_kwargs.update(base_path=Path(ticket['model_path']), module=None, schedule_name=None)
    model_kwargs.update(resume=1, selection=0, stage=ticket['stage'], start=ticket['start'],
                        end=ticket['end'], short_test=ticket['short_test'])
    model_kwargs.pop('lifecycle_options', None)


def allows_empty_fit_resume() -> bool:
    """Allow an empty archive only after pausing a fresh run before fitting."""
    return bool((_resume.get() or {}).get('allow_empty_fit'))


def validate_checkpoint(ticket, field='weights'):
    from src.res.model.lifecycle.state import _checksum

    base = Path(ticket['model_path'])
    if not base.is_dir():
        raise FileNotFoundError(f'Maintenance resume directory is missing: {base}')
    for relative, digest in ticket[field].items():
        path = (metadata_path(base, 'lifecycle.yaml') if field == 'config_files'
                and relative in ('configs/lifecycle.yaml', 'metadata/lifecycle.yaml') else base / relative)
        if not path.is_file() or _checksum(path) != digest:
            raise ValueError(f'Maintenance resume checkpoint is missing or changed: {path}')


def validate_active_checkpoint() -> list[tuple[int, int]]:
    if ticket := _resume.get():
        validate_checkpoint(ticket)
        # Older tickets only recorded the completed prefix, including reused weights.
        return [(int(d), int(n)) for d, n in ticket.get('retrained', ticket['completed'])]
    return []


def previous_training_run():
    if ticket := _resume.get():
        return ticket['id']
    return None


def validate_remaining_nodes(nodes, pending):
    if ticket := _resume.get():
        completed = {tuple(node) for node in ticket['completed']}
        if completed.difference(nodes) or completed.intersection(pending):
            raise ValueError('Saved training nodes no longer match the model configuration or data')


def execute(request):
    """Run under the normal idle training admission and supervision."""
    from src.ops.paths import ROOT
    from src.shared.python_script import as_script_main
    from src.res.model.workflow.execution import ScheduleWorklist
    from src.shared.dynamic_import import dynamic_modules

    ticket_id = request.get('resume_ticket_id', request['id'])
    ticket = json.loads((runtime_dir() / 'maintenance-resumes' / f'{ticket_id}.json').read_text())
    if (rollback_id := ticket.get('blocked_by_data_rollback')):
        from src.res.model.workflow.worklist_state import AutomaticDeferred

        raise AutomaticDeferred(f'Training checkpoint {ticket_id} overlaps data rollback {rollback_id}')
    if ticket['entry'] == 'model_update':
        from .model_update_work import resume

        return resume(ticket)
    if ticket['entry'] == 'promotion':
        from . import model_lifecycle
        from .runtime import RunStore
        from src.res.model.lifecycle.lifecycle_promotion import still_requested
        from src.res.model.workflow.worklist_state import AutomaticDeferred
        if not still_requested(ticket['promotion_request']):
            raise AutomaticDeferred('Paused lifecycle declaration or target was superseded')
        validate_checkpoint(ticket, 'config_files')
        validate_checkpoint(ticket)
        with continuation(ticket):
            return model_lifecycle.execute(
                request | {'promotion_request': ticket['promotion_request']}, RunStore(),
                expected_candidate=Path(ticket['model_path']))
    if ticket['worklist']:
        sys.argv = [str(ScheduleWorklist.SCHEDULE_SCRIPT)]
        return ScheduleWorklist(automatic=True, maintenance_ticket=ticket).run()
    with continuation(ticket):
        script = resolve_entrypoint(ENTRIES[ticket['entry']], ROOT)
        sys.argv = [str(script)]
        with as_script_main(script):
            main = next(iter(dynamic_modules(script))).main
            options = {'email': ticket['email'], 'short_test': ticket['short_test']}
            if 'mail_sync' in ticket:
                options['mail_sync'] = ticket['mail_sync']
            if ticket['entry'] == 'schedule':
                options.update(schedule_name=ticket['schedule_name'], resume=True,
                               base_path=ticket['model_path'])
            try:
                result = main(**options)
            except TrainingPaused as pause:
                enqueue(pause)
                return pause
        if not (result.success and result.execution_success):
            raise RuntimeError(f'Maintenance continuation failed: {ticket["model_path"]}')
        return None
