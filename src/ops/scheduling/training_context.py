"""Bind training services to the existing scheduler, continuation tickets and artifact exchange."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, ExitStack, nullcontext
from itertools import chain
from pathlib import Path
from time import monotonic
from typing import Literal, TYPE_CHECKING

from src.shared.model_update_activity import AutomaticUpdateWaiting
from src.proj import MACHINE, Proj
from src.proj.util.script.result import ScriptResult, TrainingCudaUnavailable
from src.res.model.core.model_path import ModelPath
from src.res.model.training.context import CheckpointStage, TrainingOperations, TrainingPause
from . import training_maintenance, training_scheduler, model_update_notifications

if TYPE_CHECKING:
    from src.res.model.training.base_trainer import BaseTrainer
    from src.res.model.training.trainer import ModelTrainer
    from src.res.model.workflow.model_update_graph import UpdateGraph

__all__ = ['ManagedTrainingContext']


class ManagedTrainingContext(TrainingOperations):
    """Stateless bindings resolve the current task and scheduler state at each call."""

    def permit(self) -> AbstractContextManager[object]:
        from .maintenance_gate import script_permit

        return script_permit()

    def previous_run(self) -> str | None:
        return training_maintenance.previous_training_run()

    def pause_ticket(self, error: BaseException) -> TrainingPause | None:
        return error.ticket if isinstance(error, training_maintenance.TrainingPaused) else None

    def configure_resume(self, config_kwargs: dict, model_kwargs: dict) -> None:
        training_maintenance.configure_resume(config_kwargs, model_kwargs)

    def scheduler_available(self) -> bool:
        return training_scheduler.available()

    def admit_fit(self, model_name: str, *, try_cuda: bool) -> AbstractContextManager[object]:
        from src.proj.util.script.fit_lock import FitLockNN

        resource = 'nn' if try_cuda and FitLockNN.enabled() else 'shared'
        return training_scheduler.admit('manual', model_name, resource=resource, checkpointable=self.checkpointable())

    def checkpointable(self) -> bool:
        return training_maintenance.checkpoint_group() is not None

    def validate_active_checkpoint(self) -> list[tuple[int, int]]:
        return training_maintenance.validate_active_checkpoint()

    def validate_remaining_nodes(self, nodes: Sequence[tuple[int, int]], pending: set[tuple[int, int]]) -> None:
        training_maintenance.validate_remaining_nodes(nodes, pending)

    def checkpoint(self, trainer: BaseTrainer, *, testing: bool = False, after_stage: CheckpointStage | None = None) -> None:
        if after_stage is not None:
            training_maintenance.checkpoint(trainer, after_stage=after_stage)
        elif testing:
            training_maintenance.checkpoint(trainer, testing=True)
        else:
            training_maintenance.checkpoint(trainer)

    def mark_phase(self, phase: str) -> None:
        model_update_notifications.mark_phase(phase)

    def completed_node(self, stage: Literal['fit', 'test'], date: int, number: int) -> None:
        model_update_notifications.completed_node(stage, date, number)

    def model_run(self, trainer: BaseTrainer) -> AbstractContextManager[object]:
        from src.ops.artifact_exchange.research import model_run

        return model_run(trainer)

    @staticmethod
    def update_models(trainer_type: type[ModelTrainer], force_update: bool = False, *,
                      production_notice: Callable[[str, str], None] | None = None) -> ScriptResult:
        if not MACHINE.cuda_server:
            return ScriptResult.skipped(f'Production training requires a CUDA server; host: {MACHINE.name}.')
        else:
            Proj.exit_files.ban('detailed_alpha_data' , 'detailed_alpha_plot')
            from src.res.model.lifecycle.manager import ModelLifecycle
            from src.proj.util.script.fit_lock import FitLock
            from src.res.model.workflow.model_update import ModelUpdate, scan_model_updates
            from .model_update_work import advance_model_update
            from src.ops.scheduling.model_update_health import (
                check_admission, failed_upstream, inspect_health, ordered_models, production_update, read_health,
                verify_scheduled_build,
            )

            try:
                graph = inspect_health() if production_notice else None
            except AutomaticUpdateWaiting as exc:
                return ScriptResult.deferred(str(exc))
            if graph is not None and (cycle := graph.cycle()):
                return ScriptResult.deferred('Automatic model updates paused: ' + ' → '.join(cycle))
            successes = []
            already_updated = []
            failures = []
            scan_errors = []

            def scan_error(name, exc):
                exc.add_note(f'Inspecting production model {name}')
                failures.append(exc)
                scan_errors.append(f'{name}: {type(exc).__name__}: {exc}')

            try:
                requests = ModelLifecycle.inspect_registered(
                    force_check=force_update, on_error=scan_error)
                repairing = {request['base'] for request in requests}
                tests = [plan for plan in scan_model_updates(production_only=True, on_error=scan_error)
                         if str(ModelPath(plan['model']).base) not in repairing and plan['reason'] == 'due'
                         and not plan['missing_nodes'] and (plan['missing_tests'] or plan['pending_metrics'])]
            except Exception as exc:
                if production_notice:
                    production_notice('finished', f'Production model scan failed: {type(exc).__name__}: {exc}')
                raise
            if not requests and not tests:
                if failures:
                    if production_notice is not None:
                        production_notice('finished', 'Production model scan failed:\n' + '\n'.join(scan_errors))
                    raise ExceptionGroup('Production model scan failed', failures)
                return ScriptResult.skipped('No production models are due for training or testing.')
            from src.ops.scheduling.cuda_admission import require_training_cuda
            try:
                if requests:
                    require_training_cuda()
            except TrainingCudaUnavailable as exc:
                return ScriptResult.deferred(str(exc))
            names = ', '.join([request['name'] for request in requests] + [plan['model'] for plan in tests])
            first_wait_message: str | None = None
            reported_start = False

            def on_wait(elapsed):
                nonlocal first_wait_message
                message = f'Waiting for training lock ({elapsed:.0f}s elapsed). Due models: {names}'
                trainer_type.logger.info(message)
                if first_wait_message is None:
                    first_wait_message = message

            guard = FitLock.production_guard(on_wait=on_wait) if production_notice and requests else nullcontext(0.)
            admission = (training_scheduler.admit('production', names, on_wait=on_wait) if production_notice
                         else training_scheduler.admit('manual', names, resource='nn'))
            with admission as admitted, guard as wait_seconds:
                wait_seconds += (admitted or {}).get('wait_seconds', 0.)
                batch_started = monotonic()
                training_message = f'Acquired training lock after {wait_seconds:.1f}s. Due models: {names}'
                if production_notice:
                    trainer_type.logger.info(training_message)

                def on_repair_start():
                    nonlocal reported_start
                    if production_notice is not None and not reported_start:
                        reported_start = True
                        if first_wait_message is not None:
                            production_notice('waiting', first_wait_message)
                        production_notice('training', training_message)

                repair_errors = []
                pending: dict[str, tuple[dict | None, ModelUpdate | None]] = {
                    (graph.names.get(str(request['name']), str(request['name'])) if graph is not None else str(request['name'])):
                    (request, None)
                    for request in requests}
                pending.update({plan['model']: (None, plan) for plan in tests})
                blocked: set[str] = set()
                ordered = (((name, name, None) for name in pending) if graph is None
                           else ordered_models(pending, graph, deferred=blocked.update))
                failed_upstreams: set[str] = set()
                for original, normalized, graph in ordered:
                    request, plan = pending[original]
                    name = normalized
                    try:
                        if graph is not None:
                            if failed_upstream(graph, normalized, failed_upstreams):
                                raise AutomaticUpdateWaiting(f'{normalized} waiting for a failed upstream update')
                            check_admission(normalized, production=True, graph=graph)
                            context = production_update()
                        else:
                            context = nullcontext()
                        with context:
                            if request is not None:
                                if graph is not None and (normalized != original or graph.edges.get(normalized)):
                                    fresh = ModelLifecycle.inspect_registered(only=normalized, on_error=scan_error)
                                    if not fresh:
                                        already_updated.append(name)
                                        continue
                                    request = fresh[0]
                                manager = ModelLifecycle(Path(request['base']))
                                expected = graph.builds.get(normalized, '') if graph is not None else ''
                                with manager.lock(existing_only=True) if expected else nullcontext():
                                    verify_scheduled_build(manager.base, expected)
                                    changed = manager.repair(
                                        request, trainer_type.GO, on_start=on_repair_start if production_notice else None)
                            else:
                                assert plan is not None
                                if normalized != original:
                                    fresh_tests = scan_model_updates([normalized], production_only=True)
                                    if not fresh_tests or fresh_tests[0]['build'] != plan['build']:
                                        blocked.add(normalized)
                                        continue
                                    plan = fresh_tests[0]
                                result = advance_model_update(plan, test_only=True)
                                if result['status'] == 'blocked':
                                    raise AutomaticUpdateWaiting(result['reason'])
                                changed = result['status'] == 'success'
                        (successes if changed else already_updated).append(name)
                    except AutomaticUpdateWaiting as exc:
                        trainer_type.logger.note(str(exc))
                        blocked.add(name)
                        failed_upstreams.add(normalized)
                        if graph is not None and (build := graph.builds.get(normalized)):
                            failed_upstreams.add(build)
                        if read_health().get('cycle'):
                            break
                    except TrainingCudaUnavailable as exc:
                        return ScriptResult.deferred(str(exc))
                    except Exception as exc:
                        exc.add_note(f'Production model {name}')
                        trainer_type.logger.error(f'Update failed for {name}: {exc}')
                        repair_errors.append(f'{name}: {type(exc).__name__}: {exc}')
                        failures.append(exc)
                        failed_upstreams.add(normalized)
                        if graph is not None and (build := graph.builds.get(normalized)):
                            failed_upstreams.add(build)
            summary = '\n'.join([
                f'Wait for training lock: {wait_seconds:.1f}s',
                f'Batch execution: {monotonic() - batch_started:.1f}s',
                'Updated models: ' + (', '.join(successes) or 'none'),
                'Already updated: ' + (', '.join(already_updated) or 'none'),
                'Failed models: ' + ('\n'.join(repair_errors) or 'none'),
                'Scan errors: ' + ('\n'.join(scan_errors) or 'none'),
            ])
            if production_notice and (successes or failures):
                production_notice('finished', summary)
            if failures:
                error = ExceptionGroup('Production model updates failed', failures)
                error.add_note(summary)
                raise error
            if blocked:
                return ScriptResult.deferred(summary + '\nWaiting models: ' + ', '.join(sorted(blocked)))
            if not successes:
                return ScriptResult.skipped('Production models were already updated before repair: ' + ', '.join(already_updated))
            return ScriptResult.success(summary)

    @staticmethod
    def resume_testing(trainer_type: type[ModelTrainer], models=True, factors=True, force_resume=False, test_plot: bool = True,
                       wait_async_save: bool = True, *, automatic: bool = False):
        """
        Resume testing prediction models and factors.

        A failure of one testee is logged and skipped so the remaining
        models/factors (and the outer daily update) can continue.
        """

        from src.ops.scheduling.model_update_health import (
            check_admission, failed_upstream, inspect_health, ordered_models, production_update,
            verify_scheduled_build,
        )

        try:
            graph = inspect_health() if automatic and models else None
        except AutomaticUpdateWaiting as exc:
            trainer_type.logger.warning(str(exc))
            graph, models = None, False
        if graph is not None and (cycle := graph.cycle()):
            trainer_type.logger.note('Automatic model tests paused: ' + ' → '.join(cycle))
            models = False
        resumable_models = trainer_type.resumable_models() if models else []
        if graph is not None and models:
            order = {name: index for index, name in enumerate(graph.order(model.full_name for model in resumable_models))}
            resumable_models.sort(key=lambda model: order[model.full_name])
        resumable_factors = trainer_type.resumable_factors() if factors else []

        if len(resumable_models) + len(resumable_factors) == 0:
            trainer_type.logger.alert1('No models or factors to resume testing!')
            return

        testees = [('Factor' , factor) for factor in resumable_factors] + [('Model' , model) for model in resumable_models]

        trainer_type.logger.stdout_pairs(testees , title = f'Resume Testing {len(resumable_models) + len(resumable_factors)} factors and models:')
        trainer_type.logger.divider()
        Proj.exit_files.ban('detailed_alpha_data' , 'detailed_alpha_plot')

        from src.res.model.lifecycle.manager import ModelLifecycle
        from src.proj.db.io.async_saver import AsyncSaver
        from src.res.model.training.deferred_saves import DeferredModelSaves

        trainer_type.logger.info(f'Resume testing options · test_plot={test_plot} · wait_async_save={wait_async_save}')
        failures: set[str] = set()
        pending: dict[Path, tuple[str, DeferredModelSaves, ExitStack, bool]] = {}
        failed_models: set[str] = set()
        saved_builds: dict[Path, str] = {}

        def failed(title: str, error: Exception) -> None:
            failures.add(title)
            trainer_type.logger.error(f'Resume testing {title} failed: {error}')
            trainer_type.logger.print_exc(error)
            trainer_type.logger.conclude(f'Resume testing {title} failed: {error}', level='error')

        def finish(path: Path) -> bool:
            title, saves, lease, succeeded = pending.pop(path)
            build = saved_builds.pop(path, '')
            with lease:
                try:
                    saves.finish(model_succeeded=succeeded)
                except Exception as error:
                    failed(title, error)
                    if build:
                        failed_models.add(build)
                    return False
            return succeeded

        def saving_paths(current: UpdateGraph, name: str) -> list[tuple[str, Path]]:
            return [(upstream, path) for upstream in sorted(current.upstream(name))
                    if (path := ModelPath(upstream).base.resolve()) in pending]

        def finish_upstreams(current: UpdateGraph, name: str) -> None:
            for upstream, previous in saving_paths(current, name):
                if not finish(previous):
                    failed_models.add(upstream)

        def work():
            if graph is None or not models:
                yield from ((kind, path, None) for kind, path in testees)
                return
            factors_only = (('Factor', factor, None) for factor in resumable_factors)
            models_only = (('Model', ModelPath(name), current) for _, name, current in ordered_models(
                (model.full_name for model in resumable_models), graph,
                lambda current, name: any(not pending[path][1].ready() for _, path in saving_paths(current, name)),
                finish_upstreams=finish_upstreams))
            yield from chain(factors_only, models_only)

        try:
            for testee_type, testee_path, current_graph in work():
                path = testee_path.base.resolve()
                for previous in list(pending):
                    if previous == path or pending[previous][1].ready():
                        if not finish(previous) and automatic:
                            failed_models.add(ModelPath(previous).full_name)
                title = f'{testee_type} {testee_path.base.name}'
                saves = None if wait_async_save else DeferredModelSaves()
                succeeded = False
                with ExitStack() as lease:
                    try:
                        is_automatic_model = automatic and testee_type == 'Model'
                        if is_automatic_model and current_graph is not None:
                            finish_upstreams(current_graph, testee_path.full_name)
                            if failed_upstream(current_graph, testee_path.full_name, failed_models):
                                raise AutomaticUpdateWaiting(f'{testee_path.full_name} waiting for an upstream update')
                            check_admission(testee_path.full_name, graph=current_graph)
                        if saves is not None or is_automatic_model:
                            lease.enter_context(ModelLifecycle(path).lock(existing_only=is_automatic_model))
                        if current_graph is not None:
                            verify_scheduled_build(path, current_graph.builds.get(testee_path.full_name, ''))
                        with (production_update() if is_automatic_model else nullcontext(),
                              saves.scope() if saves is not None else AsyncSaver.verified_writes()):
                            trainer_type.GO(base_path=testee_path, short_test=False, title=f'Resume Testing {title}',
                                   paragraph=True, check_operation=None if force_resume or test_plot else 'resume_testing',
                                   log_operation='resume_testing', use_data='both', test_plot=test_plot,
                                   stage=2, resume=1, selection=0, deferred_saves=saves)
                            succeeded = True
                    except AutomaticUpdateWaiting as error:
                        trainer_type.logger.note(str(error))
                        if is_automatic_model:
                            failed_models.add(testee_path.full_name)
                            if current_graph is not None and (build := current_graph.builds.get(testee_path.full_name)):
                                failed_models.add(build)
                    except Exception as error:
                        failed(title, error)
                        if is_automatic_model:
                            failed_models.add(testee_path.full_name)
                            if current_graph is not None and (build := current_graph.builds.get(testee_path.full_name)):
                                failed_models.add(build)
                    finally:
                        if saves is not None:
                            pending[path] = (title, saves, lease.pop_all(), succeeded)
                            if current_graph is not None and (build := current_graph.builds.get(testee_path.full_name)):
                                saved_builds[path] = build
        finally:
            for path in list(pending):
                finish(path)
        if failures:
            trainer_type.logger.alert1(f'{len(failures)} / {len(testees)} resume testing failed: {sorted(failures)}')
