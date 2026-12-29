"""Queue idle work in watchdog; execute one schedule in an independent service."""
from __future__ import annotations

__all__ = [
    'OWNER',
    'ACTIVE',
    'DEFERRED',
    'settings',
    'queue_lock',
    'version',
    'gpu_memory_percent',
    'idle_reason',
    'worklist_schedules',
    'candidate',
    'dispatch',
    'worker',
    'child',
    'reset_worklist',
    'reset',
    'main',
]

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack

import portalocker
import psutil

from .config import installed_config, runtime_dir
from .runtime import RunStore, members, process_cgroup, boot_id, finish_idle_event

from src.ops import version_patch
from src.ops.console import logger
from src.shared.model_update_activity import MODEL_UPDATE, is_model_update

OWNER = 'idle_worklist'
ACTIVE = {'queued', 'starting', 'running', 'terminating', 'finalizing'}
DEFERRED = 75


def settings() -> dict:
    config = installed_config() or {}
    return config.get('watchdog', {}).get('jobs', {}).get(OWNER, {})


def queue_lock():
    directory = runtime_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return portalocker.Lock(str(directory / 'idle_queue.lock'), timeout=0)


def version(revisions: dict) -> str:
    return hashlib.sha256(json.dumps(revisions, sort_keys=True).encode()).hexdigest()


def gpu_memory_percent(*, releasing: set[int] | None = None) -> float:
    """Probe the GPU used as cuda:0; an ambiguous/unreadable device is not idle."""
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True,
                            timeout=10, check=True)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0].strip()
    rows = [tuple(value.strip() for value in line.split(',')) for line in result.stdout.splitlines()]
    selected = [row for row in rows if len(row) == 4 and
                (row[0] == visible or (visible.startswith('GPU-') and row[1].startswith(visible)))]
    if len(selected) != 1 or float(selected[0][3]) <= 0:
        raise ValueError('Cannot identify cuda:0 GPU memory')
    _, device, used, total = selected[0]
    releasable = 0.
    if releasing:
        processes = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                    '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                   timeout=10, check=True)
        for line in processes.stdout.splitlines():
            device_uuid, pid, memory = (value.strip() for value in line.split(','))
            if device_uuid == device and int(pid) in releasing:
                releasable += float(memory)
    return max(float(used) - releasable, 0.) / float(total) * 100


def idle_reason(options: dict, *, continuation: bool = False, releasing: set[int] | None = None) -> str | None:
    from .maintenance_gate import configured, pending
    from .autofix_store import state_dir
    from .channels import enabled as channels_enabled
    if not channels_enabled() and configured() and pending(state_dir()):
        return 'autofix maintenance pending'
    from src.proj import MACHINE
    from src.proj.util.script import FitLock
    if sys.platform != 'linux' or (not continuation and not MACHINE.cuda_server):
        return 'requires a CUDA server on Linux'
    if not releasing and FitLock.is_held():
        return 'fit lock occupied'
    if not MACHINE.cuda_server:
        return None
    try:
        used = gpu_memory_percent(releasing=releasing) if releasing else gpu_memory_percent()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return f'GPU probe unavailable: {exc}'
    if not 0 <= used < options.get('max_gpu_memory_percent', 20):
        return f'GPU memory busy: {used:.1f}%'
    return None


def worklist_schedules(store: RunStore) -> tuple[dict, dict, list[str]]:
    """Validate every name and durably report missing configs, even while busy."""
    from src.proj import MACHINE, PATH
    from src.res.model.workflow.worklist_state import WorklistState
    from src.res.model.workflow.worklists import load, revision_for
    worklist, _, errors = load(automatic=True)
    for error in errors:
        key = version({'error': error})
        store.event({'id': f'worklist-config-{key}', 'owner': OWNER}, 'configuration_error', error)
    entries = WorklistState.entries(worklist)
    rerun_mark = WorklistState.rerun_mark(worklist)
    schedules, missing = {}, []
    for name in dict.fromkeys([*entries, *WorklistState.requested_schedules()]):
        if name in worklist['_blocked']:
            continue
        try:
            revisions = WorklistState.revisions(name, worklist=worklist)
        except FileNotFoundError:
            missing.append(name)
            continue
        except ValueError as exc:
            key = version({'name': name, 'error': str(exc)})
            store.event({'id': f'worklist-config-{key}', 'owner': OWNER}, 'configuration_error', str(exc))
            missing.append(name)
            continue
        schedules[name] = revisions
    if missing:
        key = version({'missing': sorted(missing), 'sources': {n: revision_for(worklist, n) for n in missing}})
        detail = (f'Host: {MACHINE.name}\nWorklist: {PATH.sched_worklists}\n'
                  f'Missing schedule configs: {", ".join(missing)}\n'
                  f'Sources: {json.dumps({n: revision_for(worklist, n) for n in missing}, ensure_ascii=False)}\n'
                  f'Searched directories:\n{PATH.sched}\n{PATH.sched_shared}\n'
                  'Worklist entries must match schedule filenames without .yaml, '
                  'not model modules or input data types.\n'
                  'These schedules cannot start, even with force: true. '
                  'Correct the names or add the missing config files. '
                  'Other valid schedules remain eligible for idle training.\n'
                  f'Rerun mark: {rerun_mark}')
        # Notification-only event: never create a fictitious training run.
        store.event({'id': f'worklist-config-{key}', 'owner': OWNER}, 'configuration_error', detail)
    return worklist, schedules, missing


def candidate(store: RunStore, *, only: str | None = None, options: dict | None = None) -> dict | None:
    worklist, schedules, _ = worklist_schedules(store)
    return _candidate(store, worklist, schedules, only=only, options=options)


def _candidate(store: RunStore, worklist: dict, schedules: dict, *, only: str | None = None,
               options: dict | None = None, queued_id: str | None = None) -> dict | None:
    from src.res.model.workflow.worklist_state import WorklistState
    from src.res.model.workflow.worklists import reference_for
    from .recovery import recovery_plan, record
    from .research_pause import blocks_kind

    if blocks_kind('idle'):
        return None
    options = settings() if options is None else options
    attempts = store.owned(OWNER)
    # Explicit post-maintenance requests take precedence over ordinary worklist order.
    # Existing version/completion checks below still suppress repeat execution.
    ordered = sorted(schedules.items(), key=lambda item: 'training_request' not in item[1])
    for name, revisions in ordered:
        entry = WorklistState.options(worklist, name)
        resume, force = entry['resume'], entry['force']
        if only is not None and name != only:
            continue
        if WorklistState.wait_reason(worklist, name, entry):
            continue
        key = version(revisions)
        latest = next((run for run in reversed(attempts) if run['task'] == name and run['version'] == key
                       and run['phase'] != 'deferred' and run.get('id') != queued_id), None)
        if latest and latest.get('suppress_auto_recovery') and not latest.get('retry_allowed'):
            continue
        recovery = {}
        if latest and latest['phase'] != 'complete' and not latest.get('retry_allowed'):
            if latest['phase'] in ACTIVE:
                continue
            recovery = recovery_plan(store, latest, options)
            record(store, latest['id'], recovery=recovery)
            if not recovery['retry']:
                continue
        state = WorklistState(name)
        try:
            with state.lock():
                previous = state.read()
                if previous and previous.get('status') == 'paused' and previous.get('revisions') == revisions:
                    continue
                already_completed = previous and previous.get('status') == 'success' and previous.get('revisions') == revisions
                reason, _ = state.decision(previous, revisions, force=force and not already_completed, resume=resume)
        except portalocker.LockException:
            continue
        if reason != 'completed':
            resume_request = {field: recovery[field] for field in
                              ('parent_run_id', 'retry_index', 'retry_not_before') if field in recovery}
            return {'task': name, 'version': key, 'revisions': revisions, **resume_request,
                    'schedule_reference': reference_for(worklist, name),
                    'rerun_mark': WorklistState.rerun_mark(worklist.get('_sources', {}).get(name, {}).get('doc', worklist))}
    return None


def _defer_retired_requests(store: RunStore) -> None:
    retired = {'nn_metrics_ab': 'NN metrics A/B workflow retired',
               'model_lifecycle': 'Production training runs in production_model_update'}
    for run in store.owned(OWNER):
        if run['phase'] != 'queued':
            continue
        if run.get('task_kind') == MODEL_UPDATE:
            from src.res.model.core.model_path import ModelPath
            from src.res.model.workflow.model_update import automatic_model_eligible

            eligible = automatic_model_eligible(ModelPath(run['task']))
            if eligible is None:
                store.put(run | {'phase': 'deferred', 'finished_at': time.time(),
                                 'blocked_by': 'Cannot verify completed fit'})
            elif not eligible:
                run.update(phase='cancelled', result_reason='Automatic update eligibility changed',
                           suppress_auto_recovery=True, finished_at=time.time())
                store.put(run)
        if run.get('task_kind') in retired:
            run.update(phase='deferred', blocked_by=retired[run['task_kind']])
            store.put(run)


def dispatch(options: dict, store: RunStore | None = None) -> dict:
    from .task_pause import PAUSE_REASON, paused
    if paused():
        return {'idle_worklist': PAUSE_REASON}
    try:
        with version_patch.business_lease(runtime_dir()):
            return _dispatch(options, store or RunStore(), admit_update_resumes=False)
    except version_patch.CodeBusy as exc:
        return {'idle_worklist': str(exc)}


def _gpu_waiting(request: dict) -> dict:
    return {'gpu_waiting': {'queued_id': request['id'], 'version': request['version'],
                            'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0].strip(),
                            'checked_at': time.time()}}


def _dispatch(options: dict, store: RunStore, *, non_production: dict | None = None,
              blocked_resumes: frozenset[str] = frozenset(), admit_update_resumes: bool = True) -> dict:
    from . import model_lifecycle
    from . import rl_experiment as rl
    from . import research_pause
    from . import training_maintenance as maintenance
    from . import training_scheduler as scheduler
    with queue_lock():
        mode, switching = scheduler.policy()
        if switching:
            return {'idle_worklist': 'waiting for training scheduler mode transition'}
        _defer_retired_requests(store)
        research_paused = research_pause.active() is not None
        observed_rl = None if research_paused else rl.observe(store, throttle=True)
        resumed_rl = rl.paused_candidate(store) if not research_paused and rl.settings().get('enabled') else None
        rl_request = resumed_rl or observed_rl
        # Superseded queues are deferrals, not attempted training. Running jobs
        # keep their exact snapshot even if the configuration changes.
        state = rl.status(store)
        for run in ([] if research_paused else store.owned(OWNER)):
            if run.get('task_kind') == rl.TASK and run['phase'] == 'queued' and not run.get('rl_paused_parent'):
                if state.get('version') != run['version'] or state.get('status') not in {'queued', 'pending'}:
                    run['phase'] = 'deferred'
                    store.put(run)
        worklist, schedules, missing = worklist_schedules(store) if options.get('enabled') else ({}, {}, [])
        diagnostics = {'missing_schedules': missing} if missing else {}
        maintenance_enabled = maintenance.available()
        blocker = maintenance.maintenance_request('research') if maintenance_enabled else None
        if options.get('enabled') and mode in ('observe', 'unified'):
            ready = not blocker and _promotion_resources_ready(options, store, scheduler.active_idle_runs())
            upgrade = model_lifecycle.candidate(store, options, observe=mode == 'observe') if ready else None
            scheduler.discover_promotion(upgrade, ready)
        active = [run for run in store.owned(OWNER) if run['phase'] in ACTIVE
                  and (run['phase'] != 'queued' or not research_pause.blocks_run(run))]
        yielding = (mode == 'unified' and active and all(
            scheduler.automatic_kind(run) in ('rl', 'non_production') and run['phase'] != 'queued' for run in active))
        if active and not yielding:
            rl.waiting(store, 'another idle training is queued or active')
            queued = active[0]
            if (len(active) == 1 and not blocker and not research_paused and queued['phase'] == 'queued'
                    and not queued.get('task_kind') and not queued.get('blocked_by')
                    and not queued.get('suppress_auto_recovery') and queued.get('task') in schedules
                    and not idle_reason(options)):
                eligible = _candidate(store, worklist, schedules, only=queued['task'], options=options,
                                      queued_id=queued['id'])
                if eligible and eligible['version'] == queued['version']:
                    diagnostics.update(_gpu_waiting(queued))
            return {'idle_worklist': 'queued or active', **diagnostics}
        if blocker:
            reason = f'waiting for {blocker["kind"]}'
            rl.waiting(store, reason)
            return {'idle_worklist': reason, **diagnostics}
        resume = (_continuation(store, mode, omit=blocked_resumes, include_updates=admit_update_resumes)
                  if maintenance_enabled else None)
        releasing = ({proc.pid for run in active for proc in members(run)} if yielding else set())
        if reason := idle_reason(options, continuation=bool(resume), releasing=releasing):
            rl.waiting(store, reason)
            return {'idle_worklist': reason, **diagnostics}
        model_request = _candidate(store, worklist, schedules, options=options) if schedules else None
        request = model_request or rl_request
        from .factor_sequence import observe as observe_factor_sequence
        request = (observe_factor_sequence(store) if options.get('enabled') and not research_paused else None) or request
        if resume and (not request or scheduler.PRIORITY[scheduler.automatic_kind(resume)]
                       <= scheduler.PRIORITY[scheduler.automatic_kind(request)]):
            request = resume
        request = _prefer_promotion(store, options, mode, request)
        if yielding and request and any(
            scheduler.PRIORITY[scheduler.automatic_kind(request)] >= scheduler.PRIORITY[scheduler.automatic_kind(run)]
            for run in active
        ):
            request = None
        if request is None and not yielding and mode == 'unified' and not research_paused:
            request = non_production
        if request is None:
            return {'idle_worklist': 'research paused' if research_paused else 'no eligible schedules', **diagnostics}
        _queue(request, store, options)
        waiting_gpu = {}
        if request is model_request and not yielding:
            waiting_gpu = _gpu_waiting(request)
        return {'queued': request['task'], 'version': request['version'], **diagnostics, **waiting_gpu}


def _promotion_resources_ready(options, store, idle_runs):
    try:
        releasing = {proc.pid for identity in idle_runs for proc in members(store.get(identity))}
    except (KeyError, OSError, psutil.Error, RuntimeError):
        return False
    return idle_reason(options, releasing=releasing) is None


def _continuation(store, mode, *, omit=frozenset(), include_updates=True):
    from . import training_maintenance as maintenance
    return maintenance.candidate(store, unified=mode == 'unified', omit=omit, include_updates=include_updates)


def _blocked_update_resumes(store):
    """Preflight pending tickets outside the scheduler queue lock."""
    from . import training_maintenance as maintenance
    from .model_update_health import AutomaticUpdateWaiting, inspect_health, pending_updates
    from src.res.model.workflow.model_update import scan_model_updates

    queued = [row for row in store.owned(OWNER) if row['phase'] == 'queued']
    tickets = {row.get('resume_ticket_id', row['id']): row['model_update_model']
               for row in (*queued, *maintenance.candidates(store)) if row.get('model_update_model')}
    if not tickets:
        return frozenset()
    try:
        graph = inspect_health()
    except AutomaticUpdateWaiting:
        return frozenset(tickets)
    if graph.cycle():
        return frozenset(tickets)
    related = set().union(*(graph.upstream(name) for name in tickets.values()))
    due = pending_updates(production=True, non_production=True, only=related)
    plans = {plan['model']: plan for plan in scan_model_updates(tickets.values(), automatic=True)}
    return frozenset(identity for identity, name in tickets.items()
                     if name not in plans or plans[name].get('input_issues') or not plans[name]['target']
                     or graph.waiting_for(name, due))


def _prefer_promotion(store, options, mode, request):
    from . import model_lifecycle, training_maintenance
    from .training_scheduler import automatic_kind

    if not options.get('enabled'):
        return request
    if request and (automatic_kind(request) not in ('idle', 'rl', 'non_production')
                    or (mode != 'unified' and request.get('task_kind') == training_maintenance.TASK)):
        return request
    return model_lifecycle.candidate(store, options) or request


def _queue(request, store, options):
    request.setdefault('id', uuid.uuid4().hex)
    request.update(owner=OWNER, phase='queued', queued_at=time.time(),
                   progress_timeout_seconds=options.get('progress_timeout_seconds', 43200), timeout_seconds=None)
    store.put(request)


def _launch(request: dict, store: RunStore, code_fd: int) -> int:
    if store.get(request['id']).get('suppress_auto_recovery'):
        return DEFERRED
    from src.proj import PATH
    if is_model_update(request) and not request.get('model_update_work_id'):
        parent = store.get(request['parent_run_id']) if request.get('parent_run_id') else {}
        request['model_update_work_id'] = parent.get('model_update_work_id') or request['id']
    log = runtime_dir() / 'idle_worklist' / f'{request["id"]}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    request.update(phase='starting', started_at=time.time(), uid=os.getuid(), log_path=str(log),
                   research_pause_contract=1,
                   script_email_enabled=request.get('script_email_enabled', not request.get('no_email', False)),
                   invocation_id=os.environ.get('INVOCATION_ID'),
                   runner_pid=os.getpid(), runner_created=psutil.Process().create_time(), boot_id=boot_id())
    from src.ops.tasks.launch import capture_launch
    launch = capture_launch(PATH.main)
    store.put(request)
    read_fd, write_fd = os.pipe()
    child = None
    try:
        env = dict(os.environ, LEARNDL_MANAGED_RUN=request['id'], LEARNDL_GATE_FD=str(read_fd), PYTHONUNBUFFERED='1')
        from .maintenance_gate import pass_fds, child_env
        env.update(child_env())
        with log.open('ab', buffering=0) as output:
            child = subprocess.Popen([sys.executable, '-u', '-m', 'src.ops.scheduling.idle_worklist', '_child', request['id']],
                                     cwd=PATH.main, env=env, start_new_session=True, pass_fds=(read_fd, code_fd, *pass_fds()),
                                     stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
        request.update(launch=launch, pid=child.pid, process_created=psutil.Process(child.pid).create_time(), phase='running')
        cgroup = process_cgroup(child.pid)
        if cgroup and cgroup.endswith('/learndl-idle-worklist.service'):
            request['cgroup'] = cgroup
        store.put(request)
        store.event(request, 'started', 'Automatic schedule process started.')
        os.write(write_fd, b'1')
    except BaseException as exc:
        if child is not None:
            child.kill()
            child.wait()
        request.update(phase='error', finished_at=time.time())
        store.put(request)
        detail = f'Launcher failed: {type(exc).__name__}: {exc}'
        if is_model_update(request):
            finish_idle_event(store, request, detail)
        else:
            store.event(request, 'finished', detail)
        raise
    finally:
        os.close(read_fd)
        os.close(write_fd)
    code = child.wait()
    while members(request):
        time.sleep(1)
    with store.connect() as connection:
        connection.execute('BEGIN IMMEDIATE')
        current = store.get(request['id'])
        current['returncode'] = code
        connection.execute('UPDATE runs SET data=? WHERE id=?', (json.dumps(current), request['id']))
    # Watchdog finalizes and sends durable notifications, including if we die here.
    return 0 if code == DEFERRED else code if code >= 0 else 128 - code


def worker() -> int:
    """Minutely independent trigger; a queue item is required to do any work."""
    from src.proj.util.script.script_lock import ScriptLock
    from .maintenance_gate import MaintenanceBusy, permit
    from . import training_maintenance as maintenance
    from . import model_lifecycle, model_update_work, training_scheduler as scheduler
    from .task_pause import paused
    if paused():
        return 0
    try:
        with (version_patch.business_lease(runtime_dir()) as code_fd,
              ScriptLock('idle_worklist_worker', timeout=1, wait_time=2), ExitStack() as leases):
            store = RunStore()
            mode, switching = scheduler.policy()
            blocked_resumes = _blocked_update_resumes(store) if mode == 'unified' and not switching else frozenset()
            if blocked_resumes:
                with queue_lock():
                    for queued in store.owned(OWNER):
                        if (queued['phase'] == 'queued'
                                and queued.get('resume_ticket_id') in blocked_resumes):
                            store.put(queued | {'phase': 'deferred'})
            if (mode == 'unified' and not switching and model_update_work.enabled()
                    and not any(row['phase'] in ACTIVE for row in store.owned(OWNER))
                    and not maintenance.maintenance_request('research') and not idle_reason(settings())):
                # Legacy inventories can take minutes to read. Keep the Watchdog and
                # the shared queue available for higher-priority arrivals throughout.
                if _dispatch(settings(), store, blocked_resumes=blocked_resumes).get('idle_worklist') == 'no eligible schedules':
                    discovered = model_update_work.candidate(store, mode)
                    if discovered and not paused():
                        _dispatch(settings(), store, non_production=discovered, blocked_resumes=blocked_resumes)
            with queue_lock():
                mode, switching = scheduler.policy()
                if switching:
                    return 0
                _defer_retired_requests(store)
                options = settings()
                if maintenance.available() and maintenance.maintenance_request('research'):
                    return 0
                from .research_pause import blocks_run

                queued = [run for run in store.owned(OWNER) if run['phase'] == 'queued'
                          and run.get('resume_ticket_id') not in blocked_resumes and not blocks_run(run)]
                if (maintenance.available() and (mode == 'unified'
                        or not any(run.get('task_kind') == maintenance.TASK for run in queued))
                        and (resume := _continuation(store, mode, omit=blocked_resumes))):
                    _queue(resume, store, options)
                    queued.append(resume)
                if any(r.get('task_kind') == 'rl_experiment' for r in queued) and options.get('enabled') and not idle_reason(options):
                    urgent = candidate(store, options=options)
                    if urgent and not any(r['task'] == urgent['task'] and r['version'] == urgent['version'] for r in queued):
                        _queue(urgent, store, options)
                        queued.append(urgent)
                if mode == 'unified':
                    queued.sort(key=lambda run: (scheduler.PRIORITY[scheduler.automatic_kind(run)],
                                                 run.get('training_requested_at', run['queued_at']), run['id']))
                else:
                    queued.sort(key=lambda run: (run.get('task_kind') != maintenance.TASK, run.get('task_kind') == 'rl_experiment'))
                request = queued[0] if queued else None
                if mode == 'unified' and request and scheduler.automatic_kind(request) in ('idle', 'rl', 'non_production') and not idle_reason(options):
                    preferred = _prefer_promotion(store, options, mode, request)
                    if preferred is not request:
                        _queue(preferred, store, options)
                        request = preferred
                if request is None or blocks_run(request):
                    return 0
                others = [run for run in store.owned(OWNER) if run['phase'] in ACTIVE - {'queued'} and run['id'] != request['id']]
                # Candidate must ignore its own queued row, while preserving failed attempts.
                request['phase'] = 'deferred'
                store.put(request)
                if request.get('task_kind') == maintenance.TASK:
                    next_candidate = (next((row for row in maintenance.candidates(store) if row['id'] == request['id']), None)
                                      if mode == 'unified' else maintenance.candidate(store))
                elif request.get('task_kind') == 'factor_sequence':
                    from .factor_sequence import observe
                    next_candidate = observe(store) if options.get('enabled') else None
                elif request.get('task_kind') == model_lifecycle.TASK:
                    next_candidate = model_lifecycle.candidate(store, options) if options.get('enabled') else None
                elif request.get('task_kind') == model_update_work.TASK:
                    # The child rechecks this single build under its model lock at entry.
                    next_candidate = request if mode == 'unified' and model_update_work.enabled() else None
                elif request.get('task_kind') == 'rl_experiment':
                    from . import rl_experiment as rl
                    next_candidate = (rl.paused_candidate(store) if request.get('rl_paused_parent')
                                      and rl.settings().get('enabled') else rl.observe(store))
                else:
                    next_candidate = candidate(store, options=options) if options.get('enabled') else None
                if (others or idle_reason(options, continuation=request.get('task_kind') == maintenance.TASK)
                        or not next_candidate or next_candidate['task'] != request['task'] or next_candidate['version'] != request['version']
                        or (request.get('task_kind') == maintenance.TASK and next_candidate['id'] != request['id'])
                        or next_candidate.get('rl_paused_parent') != request.get('rl_paused_parent')
                        or next_candidate.get('parent_run_id') != request.get('parent_run_id')
                        or next_candidate.get('retry_index') != request.get('retry_index')):
                    return 0
                # Claim only after final priority admission; retain that lease
                # through _launch, including descendants and final writes.
                try:
                    leases.enter_context(permit(blocking=False, task_class='research', automatic=True))
                except MaintenanceBusy as exc:
                    request.update(phase='queued', blocked_by=str(exc))
                    store.put(request)
                    return 0
                decision = leases.enter_context(scheduler.admit(
                    scheduler.automatic_kind(request), request['task'], request_id=request['id'],
                    requested_at=request.get('training_requested_at', request.get('queued_at')),
                    resource=request.get('training_resource', 'all'), managed_run=request['id'],
                    checkpointable=request.get('task_kind') != 'factor_sequence' and not request.get('resume_request_id'), wait=False))
                if decision is None:
                    request.update(phase='queued', blocked_by='training scheduler admission')
                    store.put(request)
                    return 0
                request.pop('blocked_by', None)
                request.update(phase='starting', started_at=time.time())
                store.put(request)
            return _launch(request, store, code_fd)
    except version_patch.CodeBusy as exc:
        logger.info('Idle worklist waiting: %s', exc)
        return 0
    except (portalocker.LockException, BlockingIOError, TimeoutError):
        return 0


def child(run_id: str) -> int:
    gate = int(os.environ.pop('LEARNDL_GATE_FD'))
    ready = os.read(gate, 1)
    os.close(gate)
    if ready != b'1':
        return 1
    from . import training_scheduler
    with training_scheduler.managed_context(run_id):
        return _run_child(run_id)


def _run_child(run_id: str) -> int:
    store = RunStore()
    request = store.get(run_id)
    from . import training_maintenance as maintenance
    from .recovery import record
    from . import model_update_work

    if request.get('task_kind') == model_update_work.TASK:
        return model_update_work.execute(request, store)

    if request.get('task_kind') == maintenance.TASK:
        from src.res.model.lifecycle.hidden_source import HiddenSourceError
        from .model_update_health import AutomaticUpdateWaiting
        from src.res.model.workflow.worklist_state import AutomaticDeferred
        try:
            from .model_update_notifications import collect
            with collect(store, request):
                paused = maintenance.execute(request)
        except HiddenSourceError as exc:
            outcome = 'waiting_for_model_input' if request.get('model_update_work_id') else 'superseded'
            record(store, run_id, script_outcome=outcome, reason=str(exc), input_issues=exc.payload())
            return DEFERRED
        except AutomaticUpdateWaiting as exc:
            record(store, run_id, script_outcome='waiting_for_model_input', reason=str(exc))
            return DEFERRED
        except AutomaticDeferred as exc:
            record(store, run_id, script_outcome='superseded', reason=str(exc))
            return DEFERRED
        except BaseException as exc:
            record(store, run_id, script_outcome='interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'error',
                   error=f'{type(exc).__name__}: {exc}')
            raise
        if isinstance(paused, maintenance.TrainingPaused):
            maintenance.record_pause(store, run_id)
            return DEFERRED
        record(store, run_id, script_outcome='success')
        return 0
    if request.get('task_kind') in ('model_lifecycle', 'nn_metrics_ab'):
        return DEFERRED
    from . import model_lifecycle
    if request.get('task_kind') in (model_lifecycle.TASK, 'rl_experiment'):
        from src.proj.util.script.result import TrainingCudaUnavailable
        from .cuda_health import require_training_cuda
        try:
            require_training_cuda()
        except TrainingCudaUnavailable as exc:
            record(store, run_id, script_outcome='deferred', reason=str(exc))
            return DEFERRED
    if request.get('task_kind') == model_lifecycle.TASK:
        result = model_lifecycle.execute(request, store)
        return DEFERRED if isinstance(result, maintenance.TrainingPaused) else result
    if request.get('task_kind') == 'factor_sequence':
        from .factor_sequence import execute
        from .recovery import record
        try:
            return execute(request, store)
        except BaseException as exc:
            record(store, run_id, script_outcome='error', error=f'{type(exc).__name__}: {exc}')
            raise
    if request.get('task_kind') == 'rl_experiment':
        from .rl_experiment import execute
        from .recovery import record
        try:
            return execute(request, store)
        except BaseException as exc:
            record(store, run_id, script_outcome='error', error=f'{type(exc).__name__}: {exc}')
            raise
    from src.res.model.workflow.execution import ScheduleWorklist
    from src.res.model.workflow.worklist_state import AutomaticDeferred
    try:
        sys.argv = [str(ScheduleWorklist.SCHEDULE_SCRIPT)]
        paused = ScheduleWorklist(only_schedule=request['task'], automatic=True,
                                  expected_version=request['version'],
                                  recovery_run_id=run_id if request.get('parent_run_id') else None).run()
    except AutomaticDeferred:
        return DEFERRED
    except BaseException as exc:
        record(store, run_id, script_outcome='interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'error')
        raise
    if isinstance(paused, maintenance.TrainingPaused):
        maintenance.record_pause(store, run_id)
        return DEFERRED
    record(store, run_id, script_outcome='success')
    return 0


def reset_worklist(store: RunStore | None = None) -> str:
    """Treat the current worklist as new locally, preserving YAML and history.

    Training starts on subsequent idle polls and retains the worklist resume policy.
    Refuse queued/active automatic work or a locked worklist schedule.
    """
    from src.proj import PATH
    from src.res.model.workflow.worklist_state import WorklistState
    from src.res.model.lifecycle.training_history import now, write_json
    store = store or RunStore()
    with queue_lock(), ExitStack() as locks:
        if any(run['phase'] in ACTIVE for run in store.owned(OWNER)):
            raise RuntimeError('Cannot reset a queued or active worklist')
        _, schedules, missing = worklist_schedules(store)
        if missing:
            raise ValueError(f'Cannot reset worklist with missing schedules: {", ".join(missing)}')
        try:
            for name in sorted(schedules):
                locks.enter_context(WorklistState(name).lock())
        except portalocker.LockException as exc:
            raise RuntimeError('Cannot reset an active worklist schedule') from exc
        generation = uuid.uuid4().hex
        write_json(PATH.lc_machine / 'schedule_worklist' / 'reset.json',
                   {'generation': generation, 'reset_at': now()})
        return generation


def reset(schedule: str, store: RunStore | None = None) -> None:
    store = store or RunStore()
    from src.proj.env.schedules import schedule_stem
    schedule = schedule_stem(schedule)
    with queue_lock():
        runs = [run for run in store.owned(OWNER) if run['task'] == schedule]
        if any(run['phase'] in ACTIVE for run in runs):
            raise RuntimeError('Cannot reset a queued or active schedule')
        for run in runs:
            run['retry_allowed'] = True
            store.put(run)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['worker', '_child', 'status', 'worklist-status', 'rl-status', 'reset',
                                           'reset-worklist', 'cancel-resume'])
    parser.add_argument('schedule_or_run', nargs='?')
    args = parser.parse_args()
    if args.command == 'worklist-status':
        from src.res.model.workflow.worklists import load
        from src.proj import Logger
        from src.res.model.workflow.worklist_state import WorklistState
        worklist, docs, errors = load(automatic=True)
        files = []
        for doc in docs:
            states = {}
            for name, entry in doc['entries'].items():
                saved = WorklistState(name).read()
                try:
                    from src.proj.env.schedules import schedule_stem
                    revisions = WorklistState.revisions(schedule_stem(name), worklist=worklist)
                    reason, _ = WorklistState.decision(saved, revisions, force=False, resume=False)
                    paused = saved and saved.get('status') == 'paused' and saved.get('revisions') == revisions
                    status = 'paused' if paused else 'completed' if reason == 'completed' else 'pending'
                    if status == 'pending' and (waiting := WorklistState.wait_reason(worklist, schedule_stem(name), entry)):
                        status, reason = 'waiting', waiting
                    states[name] = {'status': status, 'reason': reason, 'record': saved}
                except (ValueError, FileNotFoundError) as exc:
                    states[name] = {'status': 'blocked', 'reason': str(exc), 'record': saved}
            files.append(dict(path=doc['path'], git_time=doc['time'],
                              git_commit=doc['revision']['git_commit'], schedules=states))
        Logger.stdout(json.dumps({'files': files, 'errors': errors}, default=str,
                                 ensure_ascii=False, indent=2), vb_level=0)
        return 0
    if args.command == 'worker':
        return worker()
    if args.command == 'reset-worklist':
        logger.info(f'Worklist reset: {reset_worklist()}')
        return 0
    if args.command in {'status', 'worklist-status', 'rl-status'}:
        from .recovery import evidence
        store = RunStore()
        runs = [dict(run, evidence=evidence(store, run['id'])) for run in store.owned(OWNER)]
        if args.command == 'rl-status':
            from .rl_experiment import status
            result = {'configuration': status(store),
                      'runs': [run for run in runs if run.get('task_kind') == 'rl_experiment']}
        else:
            result = runs  # Preserve the existing status JSON list.
        logger.info(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if not args.schedule_or_run:
        parser.error('schedule/run ID required')
    if args.command == 'reset':
        reset(args.schedule_or_run)
        return 0
    if args.command == 'cancel-resume':
        from .training_maintenance import cancel
        cancel(RunStore(), args.schedule_or_run)
        return 0
    return child(args.schedule_or_run)


if __name__ == '__main__':
    raise SystemExit(main())
