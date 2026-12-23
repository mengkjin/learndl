"""Non-interactive schedule worklist execution shared by CLI and automation."""
from __future__ import annotations
from collections.abc import Callable
from typing import Any
from pathlib import Path
from src.ops.scheduling.config import resolve_entrypoint
from src.proj import MACHINE, Logger
from src.shared.python_script import as_script_main
from .worklists import load as load_worklists, reference_for

__all__ = ['ScheduleWorklist']

class _ScheduleScript:
    """Resolve the entrypoint on access, including from a long-running CLI."""
    def __get__(self, instance, owner) -> Path:
        return resolve_entrypoint('schedule_model')


class ScheduleWorklist:
    """Carry out training of a predefined schedule model list."""
    def __init__(self, **kwargs):
        self.kwargs = kwargs
    max_test_schedules = 3
    SCHEDULE_SCRIPT = _ScheduleScript()
    @classmethod
    def get_schedules(cls) -> list[str]:
        from src.res.model.workflow.worklist_state import WorklistState
        worklist, _, _ = load_worklists()
        ret = list(dict.fromkeys([*WorklistState.entries(worklist),
                                 *(n for n in WorklistState.requested_schedules() if n not in worklist['_blocked'])]))
        missing = cls._unavailable(worklist, ret)
        if missing:
            Logger.warning(f'Schedule configs missing from worklist (skipped): {", ".join(missing)}')
            ret = [name for name in ret if name not in set(missing)]
        return ret if MACHINE.platform_server else ret[:cls.max_test_schedules]
    @staticmethod
    def _unavailable(worklist, names):
        from src.res.model.runtime.config.config import ScheduleConfig

        missing = []
        for name in names:
            try:
                if ScheduleConfig.check_name_exist(reference_for(worklist, name)):
                    continue
            except ValueError as exc:
                Logger.warning(str(exc))
            missing.append(name)
        return missing

    @classmethod
    def schedule_names(cls) -> str:
        schedules = cls.get_schedules()
        return ', '.join(schedules) if schedules else '(none)'
    @classmethod
    def get_schedule_resume_param(cls) -> bool:
        from src.res.model.workflow.worklist_state import WorklistState
        return WorklistState.options(load_worklists()[0], '')['resume']
    @classmethod
    def get_description(cls , **kwargs) -> str:
        return 'Carry out training of the configured schedule work list and requested schedules.'
    @classmethod
    def _load_schedule_main(cls, script: Path | None = None) -> Callable[..., Any]:
        from src.shared.dynamic_import import dynamic_modules
        script = script or cls.SCHEDULE_SCRIPT
        for module in dynamic_modules(script):
            return module.main
        raise FileNotFoundError(f'Schedule model script not found: {script}')
    @classmethod
    def _release_gpu_memory(cls , task: Any | None = None) -> None:
        """Drop retained training refs and return unused CUDA memory to the driver.

        Always safe to call after success or failure. ``empty_cache`` alone is not
        enough if ``AutoRunTask.func_return`` still holds large objects.
        """
        import gc

        import torch

        if task is not None and hasattr(task , 'func_return'):
            task.func_return = None

        gc.collect()
        if getattr(getattr(task, 'result', None), 'outcome', None) == 'deferred':
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda , 'ipc_collect'):
                torch.cuda.ipc_collect()

    @classmethod
    def _train_one_schedule(cls , main: Callable[..., Any] , **kwargs: Any) -> Any:
        """Run one schedule training and always release GPU memory afterward."""
        schedule_name = kwargs.get('schedule_name' , '?')
        Logger.note(f'Training schedule model: {schedule_name}')
        task = None
        try:
            task = main(**kwargs)
            return task
        finally:
            cls._release_gpu_memory(task)
            Logger.note(f'Schedule [{schedule_name}] finished; GPU memory released')

    def run(self) -> Any:
        from src.ops.scheduling.training_maintenance import TrainingPaused, enqueue

        try:
            return self._run()
        except TrainingPaused as pause:
            enqueue(pause)
            return pause

    def _run(self) -> None:
        import portalocker

        from src.proj.util.script.result import TrainingCudaUnavailable
        from src.res.model.workflow.worklist_state import AutomaticDeferred, WorklistState
        from src.res.model.runtime.training_history import collect_training_runs
        from src.ops.scheduling.training_maintenance import TrainingPaused, continuation, worklist_entry

        automatic = bool(self.kwargs.get('automatic'))
        ticket = self.kwargs.get('maintenance_ticket')
        automatic_source = automatic
        if ticket:
            paused = ticket['worklist']
            if 'automatic_source' in paused:
                automatic_source = paused['automatic_source']
            else:
                # Legacy idle jobs selected a single tracked item. A resumed manual batch also has a parent.
                automatic_source = bool(ticket.get('managed_parent') and not paused['remaining']
                                        and paused['revisions']['worklist'].get('git_commit'))
        worklist, _, errors = load_worklists(automatic=automatic_source)
        for error in errors:
            Logger.warning(error)
        entries = WorklistState.entries(worklist)
        schedules = list(dict.fromkeys([*entries, *(n for n in WorklistState.requested_schedules() if n not in worklist['_blocked'])]))
        missing = self._unavailable(worklist, schedules)
        if missing:
            Logger.warning(f'Schedule configs missing from worklist (skipped): {", ".join(missing)}')
            schedules = [name for name in schedules if name not in set(missing)]
        if only_schedule := self.kwargs.get('only_schedule'):
            from src.proj.env.schedules import schedule_stem
            reference_for(worklist, only_schedule)
            only_schedule = schedule_stem(only_schedule)
            if only_schedule not in schedules:
                if self.kwargs.get('automatic'):
                    raise AutomaticDeferred(f'Schedule [{only_schedule}] is no longer eligible')
                raise ValueError(f'Schedule [{only_schedule}] is no longer in worklist')
            schedules = [only_schedule]
        archived = None
        if ticket:
            paused = ticket['worklist']
            if paused['name'].startswith('factorseq_') and paused['name'] not in schedules:
                archived = paused['name']
                schedules.append(archived)
            schedules = [name for name in [paused['name'], *paused['remaining']] if name in schedules]
            if not schedules:
                raise AutomaticDeferred('Paused worklist entries were removed')
        elif not MACHINE.platform_server:
            schedules = schedules[:self.max_test_schedules]
        Logger.critical(f'Training schedule model list {", ".join(schedules)} started')
        failed = []
        script = self.SCHEDULE_SCRIPT
        with as_script_main(script):
            main = self._load_schedule_main(script)
            for index, schedule_name in enumerate(schedules):
                entry = WorklistState.options(worklist, schedule_name)
                resume, force = entry['resume'], entry['force']
                state = WorklistState(schedule_name)
                lock = state.lock()
                try:
                    lock.acquire()
                except portalocker.exceptions.LockException:
                    if self.kwargs.get('automatic'):
                        raise AutomaticDeferred('Schedule lock occupied')
                    Logger.note(f'Skip [{schedule_name}]: another worklist process is running it')
                    continue
                try:
                    if state.pending_remote_request() and not automatic_source:
                        Logger.note(f'Skip [{schedule_name}]: managed remote training is owned by the idle scheduler')
                        continue
                    resume_ticket = ticket if ticket and ticket['worklist']['name'] == schedule_name else None
                    if message := WorklistState.wait_reason(worklist, schedule_name, entry,
                                                           automatic=automatic_source,
                                                           continuing=resume_ticket is not None):
                        if self.kwargs.get('only_schedule'):
                            raise AutomaticDeferred(message)
                        Logger.note(message)
                        continue
                    previous = state.read()
                    try:
                        if schedule_name == archived and resume_ticket:
                            revisions = state.archived_factorseq_revisions(resume_ticket, worklist)
                            if not previous or previous.get('status') != 'paused' or previous.get('revisions') != revisions:
                                raise AutomaticDeferred('Retired FactorSeq pause was superseded')
                        else:
                            revisions = state.revisions(schedule_name, worklist=worklist)
                    except AutomaticDeferred as exc:
                        if schedule_name != archived or len(schedules) == 1:
                            raise
                        Logger.warning(f'Skip [{schedule_name}]: {exc}')
                        continue
                    except ValueError as exc:
                        if not state.pending_remote_request():
                            raise
                        if automatic:
                            raise AutomaticDeferred(str(exc)) from exc
                        Logger.note(f'Skip [{schedule_name}]: {exc}')
                        continue
                    if resume_ticket and (resume_ticket['worklist']['revisions'] != revisions or
                                          (previous or {}).get('maintenance_resume_id') != resume_ticket['id']):
                        # The ordinary scheduler handles the new version.
                        if len(schedules) == 1:
                            raise AutomaticDeferred('Paused worklist version was superseded')
                        continue
                    if (not resume_ticket and previous and previous.get('status') == 'paused'
                            and previous.get('revisions') == revisions):
                        if self.kwargs.get('only_schedule'):
                            raise AutomaticDeferred('Waiting for maintenance continuation')
                        continue
                    if automatic and self.kwargs.get('expected_version'):
                        from src.ops.scheduling.idle_worklist import version
                        if version(revisions) != self.kwargs['expected_version']:
                            raise AutomaticDeferred('Configuration changed before training')
                    effective_force = force and not (automatic and previous and previous.get('status') == 'success' and previous.get('revisions') == revisions)
                    reason, effective_resume = state.decision(previous, revisions, force=effective_force, resume=resume)
                    if reason == 'completed':
                        if automatic and not ticket:
                            raise AutomaticDeferred('Already completed')
                        Logger.note(f'Skip [{schedule_name}]: successful training already recorded')
                        continue
                    model_path = None  # Audit output only; the trainer selects its directory.
                    if resume_ticket:
                        effective_resume, reason = True, 'maintenance continuation'
                    if automatic and (recovery_run_id := self.kwargs.get('recovery_run_id')):
                        from src.ops.scheduling.recovery import validate_recovery_request
                        from src.ops.scheduling.runtime import RunStore
                        store = RunStore()
                        validate_recovery_request(store, store.get(recovery_run_id), schedule_name,
                                                 self.kwargs['expected_version'])
                        effective_resume, reason = True, 'abnormal exit recovery'
                    Logger.note(f'Run [{schedule_name}]: {reason}; requested_resume={effective_resume}')
                    reference = (resume_ticket['schedule_name'] if schedule_name == archived and resume_ticket
                                 else reference_for(worklist, schedule_name))
                    details: dict[str, Any] = {'revisions': revisions, 'reason': reason, 'resume': effective_resume,
                               'schedule_reference': reference,
                               'force': force, 'model_path': model_path, 'training_run_ids': [], 'options': entry}
                    state.save(status='running', **details)
                    def record_progress(run):
                        import os
                        if automatic and (managed_id := os.environ.get('LEARNDL_MANAGED_RUN')):
                            from src.ops.scheduling.recovery import child_progress
                            child_progress(managed_id, run)
                        # Persist the chosen directory before training, including hard-kill recovery.
                        if run['run_id'] not in details['training_run_ids']:
                            details['training_run_ids'].append(run['run_id'])
                        if run.get('model_path') or not effective_resume:
                            details['model_path'] = run.get('model_path')
                        state.save(status='running', **details)

                    with collect_training_runs(on_update=record_progress) as runs:
                        try:
                            metadata = {'name': schedule_name, 'revisions': revisions, 'remaining': schedules[index + 1:],
                                        'automatic_source': automatic_source,
                                        'reference': reference}
                            mail_options = {'email': True}
                            if resume_ticket:
                                mail_options.update({key: resume_ticket[key] for key in ('email', 'mail_sync')
                                                     if key in resume_ticket})
                            with worklist_entry(metadata), continuation(resume_ticket):
                                task = self._train_one_schedule(
                                    main, schedule_name=reference, short_test=entry.get('short_test'),
                                    resume=effective_resume, start=entry.get('start'), end=entry.get('end'),
                                    **mail_options,
                                    **({'stage': entry['stage']} if 'stage' in entry else {}),
                                    **({'lifecycle_options': entry['lifecycle']} if entry.get('lifecycle') else {}),
                                    **({'resume_build': entry['resume_build']} if entry.get('resume_build') else {}),
                                    resume_selection='latest' if automatic else 'interactive',
                                )
                            result = getattr(task, 'result', None)
                            if result is not None and result.outcome == 'deferred':
                                raise TrainingCudaUnavailable(result.reason)
                            if not (task.success and task.execution_success and runs
                                    and all(run['status'] == 'success' for run in runs)):
                                raise RuntimeError(f'Schedule [{schedule_name}] did not complete successfully')
                            # A pull/edit during training must not certify the new configuration.
                            if schedule_name == archived and resume_ticket:
                                current = state.archived_factorseq_revisions(
                                    resume_ticket, load_worklists(automatic=automatic_source)[0])
                            else:
                                current = state.revisions(schedule_name)
                            if current != revisions:
                                raise RuntimeError('Worklist or schedule changed during training; completion not cached')
                        except TrainingCudaUnavailable as exc:
                            state.save(status='deferred', error=str(exc), **details)
                            if automatic:
                                raise AutomaticDeferred(str(exc)) from exc
                            raise
                        except TrainingPaused as pause:
                            state.save(status='paused', maintenance_resume_id=pause.ticket['id'], **details)
                            raise
                        except BaseException as exc:
                            details['training_run_ids'] = [run['run_id'] for run in runs]
                            if runs and runs[-1].get('model_path'):
                                details['model_path'] = runs[-1]['model_path']
                            state.save(status='failed', error=f'{type(exc).__name__}: {exc}', **details)
                            if not isinstance(exc, Exception):
                                raise
                            failed.append(schedule_name)
                            Logger.warning(str(exc))
                        else:
                            details['model_path'] = runs[-1]['model_path']
                            details['training_run_ids'] = [run['run_id'] for run in runs]
                            state.save(status='success', **details)
                finally:
                    lock.release()
        if failed:
            raise RuntimeError(f'Training failed for schedules: {", ".join(failed)}')
        Logger.success('Training schedule model list completed')
