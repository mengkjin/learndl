"""Model lifecycle policy, portable provenance and daily production training plans."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from collections.abc import Callable, Mapping

from src.shared.model_manifest import ModelManifest, json_digest as _digest
from src.shared.model_provenance import metadata_path
from src.res.model.config.status_logger import rename_status_callback

from .state import LifecycleState, _read, _write, _target_digest

__all__ = ['ModelLifecycle']


class ModelLifecycle(LifecycleState):
    """Manage model dependencies, training evidence, and registered repairs."""

    @classmethod
    def configured(cls, config) -> None:
        from .hidden_source import resolve_hidden_sources

        manager = cls(config.base_path.base)
        if manager.state:
            effective = cls.snapshot(config)
            sources = config.value_dict.get('hidden_sources')
            if sources is None:
                sources = resolve_hidden_sources(config.base_path, config.input_hidden_types, phase='setup')
            effective['dependencies'] = cls.dependencies(
                config, production=manager.state.get('stage') != 'exploration', hidden=sources)
            if sources:
                effective['hidden_sources'] = [source.binding for source in sources]
            config.value_dict['lifecycle_effective'] = effective

    @classmethod
    def dependencies(cls, config, *, production: bool, hidden=None) -> dict[str, str]:
        from .model_source import model_source_path
        from src.res.model.prediction.final_source import FinalSource
        from .hidden_source import resolve_hidden_sources

        if hidden is None:
            hidden = resolve_hidden_sources(config.base_path, config.input_hidden_types, phase='lifecycle')
        paths = []
        if production:
            for source in hidden:
                cls.approved_path(source.path, registered=True)
        for expression in config.input_final_types:
            source = FinalSource.parse(expression)
            if source.kind == 'model_pred':
                paths.append((source.reference, model_source_path(source.reference)))
        signatures = {}
        for reference, path in paths:
            if production:
                cls.approved_path(path, registered=True)
            signatures[reference] = _digest({str(file.relative_to(path.base)): (file.stat().st_size, file.stat().st_mtime_ns)
                                            for file in sorted(path.archive().rglob('*.pt'))})
        return signatures

    def compatible(self, config, number: int, date: int) -> bool:
        return self._compatible(config, number, date, ModelManifest.read(self.manifest_file), self.state.get('legacy'))

    def _compatible(self, config, number: int, date: int, manifest: ModelManifest, legacy: bool | None) -> bool:
        expected = _digest(self.semantic(config.value_dict.get('lifecycle_effective', self.snapshot(config))))
        for submodel in config.submodels:
            weights = self.weights(number, date, submodel)
            if not self.required_weights(config).issubset(weights):
                return False
            record = manifest.nodes.get(f'{number}:{date}:{submodel}')
            if record is None:
                if legacy:
                    continue
                return False
            definition = record.get('definition')
            if definition != expected and config.input_hidden_types and 'effective' in (saved := manifest.expanded_node(
                    f'{number}:{date}:{submodel}')):
                effective = saved['effective']
                hidden_refs = {source.binding['reference'] for source in config.value_dict.get('hidden_sources', ())}
                effective['dependencies'] = {key: value for key, value in effective.get('dependencies', {}).items()
                                             if key not in hidden_refs}
                definition = _digest(self.semantic(effective))
            if definition != expected or record.get('weights') != weights:
                return False
        return True

    @classmethod
    def pending_nodes(cls, trainer, nodes: list[tuple], *, protect_recorded: bool = False) -> list[tuple]:
        manager = cls(trainer.base_path.base)
        state = manager.state
        if not state and not protect_recorded:
            return [(date, number) for date, number in nodes
                    if not trainer.deposition.exists(number, date)]
        manifest = ModelManifest.read(manager.manifest_file)
        if protect_recorded and (not state or not manifest.nodes):
            raise ValueError('Pinned resume requires completed nodes in the saved manifest')
        pending = []
        changed_numbers: set[int] = set()
        for date, number in nodes:
            if ((trainer.config.transfer_training and int(number) in changed_numbers)
                    or not manager._compatible(trainer.config, int(number), int(date), manifest, state.get('legacy'))):
                pending.append((date, number))
                changed_numbers.add(int(number))
        # Check the original records before transfer repair invalidates downstream nodes.
        if protect_recorded:
            overlap = [(date, number) for date, number in pending
                       if any(f'{number}:{date}:{submodel}' in manifest.nodes
                              for submodel in trainer.config.submodels)]
            if overlap:
                raise ValueError(f'Pinned resume would replace completed nodes: {overlap}')
        if pending and trainer.config.transfer_training and trainer.config.lifecycle_repair:
            # A retry after a partial transfer chain must still refit downstream nodes.
            for date, number in pending:
                for submodel in trainer.config.submodels:
                    manifest.nodes.pop(f'{number}:{date}:{submodel}', None)
            manifest.write(manager.manifest_file)
        return pending

    @classmethod
    def record_node(cls, trainer) -> None:
        manager = cls(trainer.base_path.base)
        if not manager.state:
            return
        from src.proj import Save
        Save.async_wait_all(raise_first_error=True, caller_name='ModelLifecycle.record_node')
        config = trainer.config
        manifest = ModelManifest.read(manager.manifest_file)
        for submodel in config.submodels:
            weights = manager.weights(int(trainer.model_num), int(trainer.model_date), submodel)
            if not manager.required_weights(config).issubset(weights):
                raise ValueError(f'Incomplete trained artifact: {trainer.model_date}/{submodel}')
            manifest.set_node(f'{trainer.model_num}:{trainer.model_date}:{submodel}', {
                'definition': _digest(cls.semantic(config.value_dict['lifecycle_effective'])),
                'effective': config.value_dict['lifecycle_effective'], 'weights': weights,
                'files': manager.file_stats(int(trainer.model_num), int(trainer.model_date), submodel),
                'run_id': trainer.training_run.run_id if trainer.training_run else None,
                'epoch': int(trainer.status.epoch), 'phase': int(trainer.status.phase),
                'attempt': int(trainer.status.attempt), 'previous_date': int(trainer.prev_model_date),
                'data_start': int(trainer.data.datas.date[trainer.data.d0]),
                'data_end': int(trainer.data.datas.date[max(trainer.data.d0, trainer.data.d1 - 1)]),
            })
        manifest.write(manager.manifest_file)
        if inputs := config.value_dict.get('hidden_sources'):
            from .hidden_provenance import node_inputs, record_inputs

            date, number = int(trainer.model_date), int(trainer.model_num)
            record_inputs(config.base_path, date, number, config.submodels, manifest,
                          node_inputs(config.base_path, inputs, date,
                                      start=int(trainer.data.datas.date[trainer.data.d0]),
                                      end=int(trainer.data.datas.date[max(trainer.data.d0, trainer.data.d1 - 1)])))

    def repair_plan(self, registration, state, *, end_override: int | None = None):
        from src.proj import CALENDAR
        from src.res.model.config.config import ModelConfig
        from src.res.model.core.model_path import ModelPath

        target = _read(self.target_file)
        model = target['model']
        path = ModelPath(self.base)
        start = int(registration.get('start', model['model.beg_date']))
        previous = int(CALENDAR.td(CALENDAR.today(offset=-1)))
        if end_override is None:
            saved_end = _read(path.conf_file('model')).get('model.end_date', model['model.end_date'])
            end = min(int(saved_end), int(model['model.end_date']), int(registration.get('end', model['model.end_date'])),
                      int(CALENDAR.update_to()), previous)
        else:
            end = end_override
        target_version = _target_digest(target)
        dependency_config = ModelConfig(path, stage=2, resume=1, selection=0,
                                        override=model, short_test=False, vb_level='never')
        dependencies = self.dependencies(dependency_config, production=True)
        # Calendar cutoff changes only when a new training node becomes due.
        kind = path.module_type
        interval = int(model.get('model.interval') or model[f'model.interval.{kind}'])
        grid = [int(d) for d in CALENDAR.range(int(model['model.beg_date']), end, 'td')[::interval]] if end >= start else []
        folds = model.get('train.factor_sequence.folds', [])
        if folds:
            end = min(end, max(int(d) for fold in folds for d in fold['test']))
            grid = [int(fold['model_date']) for fold in folds if int(fold['model_date']) <= end]
        training_start, grid = self.registered_nodes(grid, start)
        request = registration | {'registration_version': _digest(registration), 'target_version': target_version, 'dependencies': dependencies, 'start': start,
                                  'repair_generation': int(state.get('repair_generation', 0)),
                                  'end': end, 'training_start': training_start, 'nodes': grid}
        request['version'] = _digest({k: v for k, v in request.items() if k != 'end'})
        check_data_cutoff = not folds and not model.get('input.factor_sequence.dataset')
        return request, dependency_config, check_data_cutoff

    def _legacy_weights_available(self, config, grid: list[int]) -> bool:
        weights = self.required_weights(config)
        return all(all(self.file_stats(number, date, submodel).get(name, [0])[0] > 0 for name in weights)
                   for date in grid for number in config.model_num_list for submodel in config.submodels)

    def _accepted_artifacts(self, config, grid: list[int]) -> bool:
        manifest = ModelManifest.read(self.manifest_file)
        evaluation = _read(metadata_path(self.base, 'evaluation_manifest.json'))
        required = {f'{n}:{d}:{s}' for d in grid for n in config.model_num_list for s in config.submodels}
        return (required.issubset(manifest.nodes) and evaluation.get('status') == 'passed'
                and evaluation.get('artifacts') == manifest.artifact_digest()
                and all(self.healthy_record(key, record) for key, record in manifest.nodes.items()))

    @classmethod
    def pending_registered_repairs(cls, *, only: set[str] | None = None) -> set[str]:
        """Check the production lifecycle request without preparing or updating a model."""
        from yaml import YAMLError

        from src.res.model.core.model_path import ModelPath

        pending = set()
        for registration in cls.registrations():
            model = ModelPath(registration['name'])
            if only is not None and model.full_name not in only:
                continue
            manager = cls(model.base)
            if not model.requires_fit or not manager.target_file.is_file():
                continue
            try:
                state = manager.state
                if (state.get('force_retrain') or state.get('target_changed')
                        or state.get('status') in {'updating', 'cycle_paused', 'failed', 'needs_training'}):
                    pending.add(model.full_name)
                    continue
                request, config, _ = manager.repair_plan(registration, state)
                grid = request['nodes']
                validated = (manager._legacy_weights_available(config, grid) if state.get('legacy')
                             else manager._accepted_artifacts(config, grid))
                if grid and (state.get('accepted_request') != request['version'] or not validated):
                    pending.add(model.full_name)
            except (OSError, ValueError, KeyError, TypeError, AssertionError, YAMLError):
                pending.add(model.full_name)
        return pending

    @classmethod
    def inspect_registered(cls, *, force_check: bool = False, on_error=None,
                           only: str | None = None, end_override: int | None = None) -> list[dict[str, Any]]:
        """Reconcile the prediction registry against the calendar and accepted weights."""
        from src.proj import CALENDAR, Logger
        from src.res.model.config.config import ModelConfig
        from src.res.model.core.model_path import ModelPath
        requests = []
        for registration in cls.registrations():
            if only is not None and ModelPath(registration['name']).full_name != only:
                continue
            manager = cls(Path(registration['base']))
            try:
                active = ModelPath(registration['name'])
                if not active.requires_fit:
                    continue
                if not active.conf_file('model').is_file():
                    raise FileNotFoundError(f'Model configuration missing: {manager.base}')
                with manager.lock():
                    if not manager.file.exists():
                        config = ModelConfig(active, stage=2, resume=1, selection=0, short_test=False)
                        cls.prepare(config)
                    state = manager.state
                    if state.get('promotion_version') and (
                            state.get('promotion_stage') != 'production'
                            or state.get('status') in {'upgrading', 'upgrade_failed', 'upgrade_paused'}):
                        raise ValueError(f'Promotion has not passed production acceptance: {active.full_name}')
                    # Previous versions could point a prediction registration at another directory.
                    redirected = (state.get('approved_model') not in (None, active.full_name)
                                  if state.get('approved_model') else
                                  state.get('approved_path') not in (None, str(manager.base)))
                    if redirected:
                        manager.save(approved_model=None, approved_path=None, validated_model=None,
                                     validated_path=None, candidate_path=None, accepted_request=None,
                                     audit_version=None, legacy=bool(state.get('audit_note') or state.get('legacy')))
                    if state.get('stage') != 'production' or redirected:
                        manager.save(stage='production', target_stage='production', status='needs_training')
                    state = manager.state
                    request, dependency_config, check_data_cutoff = manager.repair_plan(
                        registration, state, end_override=end_override)
                    grid = request['nodes']
                    if not grid:
                        continue
                    accepted = state.get('accepted_request') == request['version']
                    if state.get('legacy') and not state.get('force_retrain') and not state.get('target_changed'):
                        first_audit = not state.get('audit_version')
                        if first_audit:
                            manager.save(audit_version=request['version'], status='legacy',
                                         audit_note='Historical training evidence incomplete; existing artifacts retained')
                        if (first_audit or accepted) and not force_check:
                            if manager._legacy_weights_available(dependency_config, grid):
                                if first_audit:
                                    manager.save(accepted_request=request['version'])
                                continue
                        if accepted:
                            manager.save(accepted_request=None)
                    elif accepted:
                        if manager._accepted_artifacts(dependency_config, grid):
                            continue
                        request['repair_generation'] += 1
                        manager.save(accepted_request=None, status='needs_training',
                                     repair_generation=request['repair_generation'])
                        request['version'] = _digest({k: v for k, v in request.items() if k not in ('version', 'end')})
                    if check_data_cutoff:
                        cutoff = cls.fit_sample_cutoff(dependency_config, grid[-1])
                        if CALENDAR.updated() < cutoff:
                            continue  # The both loader extends the historical dump through this date.
                    requests.append(request)
            except Exception as exc:
                Logger.warning(f'Lifecycle check failed for {registration["name"]}: {exc}')
                if on_error is not None:
                    on_error(registration['name'], exc)
        return requests

    def inspect(self) -> dict[str, Any]:
        """Return portable state, full target and available node provenance."""
        manifest = ModelManifest.read(self.manifest_file)
        return {'state': self.state, 'production': _read(self.target_file),
                'artifacts': {key: manifest.expanded_node(key) for key in manifest.nodes}}

    def configure_budget(self, *, enabled: bool = True, max_epoch: int = 20,
                         window: int = 1200, step: int = 2, mode: str = 'quick') -> None:
        self.training_options(mode, {'max_epoch': max_epoch, 'window': window, 'step': step})
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (max_epoch, window, step)):
            raise ValueError('Budget values must be positive integers')
        with self.lock():
            if self.state.get('stage') != 'exploration' or self.state.get('short_test'):
                raise ValueError('Only ordinary exploration models accept quick budgets')
            if mode == 'auto':
                raise ValueError('configure_budget requires an explicit quick, sparse or full mode')
            budget = {'enabled': enabled and mode != 'full', 'mode': mode if enabled else 'full',
                      'max_epoch': max_epoch, 'window': window, 'step': step}
            if budget != self.state.get('budget'):
                self.invalidate_evaluation()
                self.save(budget=budget, status='needs_training')

    def update_target(self, target: Mapping, *, retrain: bool = False) -> None:
        """Explicitly replace the full target; never implicitly follow a live schedule."""
        if not all(key in target for key in ('model', 'algo')):
            raise ValueError('Production target requires model and algo mappings')
        from src.ops.scheduling.model_dependency_changes import dependency_change

        with self.lock(), dependency_change(self.base):
            _write(self.target_file, rename_status_callback(target))
            self.save(target_version=_target_digest(target), status='needs_training', accepted_request=None,
                      repair_generation=int(self.state.get('repair_generation', 0)) + 1, force_retrain=retrain, target_changed=True)

    def check_registration(self, request: Mapping) -> None:
        current = next((r for r in self.registrations() if r['base'] == str(self.base)), None)
        if (current is None or current['stage'] != request['stage']
                or _digest(current) != request.get('registration_version', _digest(current))):
            raise ValueError('Lifecycle registration changed during repair')

    def repair(self, request: Mapping, run: Callable[..., Any], *, on_start: Callable[[], None] | None = None) -> bool:
        """Update in place and report whether this attempt performed the repair."""
        from src.res.model.core.model_path import ModelPath
        from src.res.model.config.config import ModelConfig
        from src.ops.artifact_exchange.research import final_model_delivery
        from src.ops.scheduling.model_update_health import AutomaticUpdateWaiting

        with self.lock(), final_model_delivery():
            target = _read(self.target_file)
            if _target_digest(target) != request['target_version']:
                raise ValueError('Lifecycle target changed; repair request is stale')
            self.check_registration(request)
            state = self.state
            if state.get('accepted_request') == request['version']:
                return False
            from src.ops.scheduling.cuda_health import require_training_cuda
            require_training_cuda()
            if on_start is not None:
                on_start()
            model = ModelPath(self.base)
            self.save(stage='production', status='updating', update_in_place=True, accepted_request=None)
            try:
                saved = ModelConfig(model, stage=2, resume=1, selection=0, short_test=False)
                matches_target = self.semantic(self.snapshot(saved)) == self.semantic(target)
                manifest = ModelManifest.read(self.manifest_file)
                if state.get('force_retrain'):
                    manifest = ModelManifest({})
                elif state.get('legacy') and matches_target and not request.get('dependencies'):
                    for number in saved.model_num_list:
                        for date in request['nodes']:
                            for submodel in saved.submodels:
                                key = f'{number}:{date}:{submodel}'
                                if key in manifest.nodes:
                                    continue
                                weights = self.weights(number, date, submodel)
                                if self.required_weights(saved).issubset(weights):
                                    manifest.nodes[key] = {'definition': _digest(self.semantic(target)),
                                                     'weights': weights, 'legacy': True,
                                                     'files': self.file_stats(number, date, submodel)}
                manifest.write(self.manifest_file)
                if state.get('target_changed') or not matches_target:
                    from src.ops.scheduling.model_dependency_changes import dependency_change

                    with dependency_change(self.base):
                        # The production snapshot is fully resolved. Keep the
                        # original schedule for provenance before removing its overrides.
                        schedule = model.conf_file('schedule')
                        if schedule.is_file() and _read(schedule):
                            _write(model.base / 'metadata' / 'schedules' / f'schedule_before_{request["target_version"]}.yaml', _read(schedule))
                        _write(schedule, {})
                        _write(model.conf_file('model'), target['model'])
                        _write(model.conf_file(f'algo.{model.model_module}'), target['algo'])
                        if target.get('boost_head'):
                            head = target['model']['model.module.nn.boost_head.boost']
                            _write(model.conf_file(f'algo.{head}'), target['boost_head'])
                self.save(legacy=False, force_retrain=False, target_changed=False)
                trainer = self.fit_and_validate(
                    request, run, title=f'Updating {model.full_name}', log_operation='update_models')
                if _target_digest(_read(self.target_file)) != request['target_version']:
                    raise ValueError('Target changed during repair')
                if self.dependencies(trainer.config, production=True) != request.get('dependencies', {}):
                    raise ValueError('Upstream dependencies changed during repair')
                self.check_registration(request)
                evaluation = {'request': dict(request), 'artifacts': ModelManifest.read(self.manifest_file).artifact_digest(),
                              'status': 'passed'}
                _write(metadata_path(model.base, 'evaluation_manifest.json'), evaluation)
                self.save(status='ready', accepted_request=request['version'], approved_path=str(self.base),
                          approved_model=model.full_name, candidate_path=None, error=None)
            except AutomaticUpdateWaiting:
                self.save(status='cycle_paused')
                raise
            except BaseException as exc:
                self.save(status='failed', error=f'{type(exc).__name__}: {exc}')
                raise
            from src.ops.artifact_exchange.production import publish_approved_model_safe
            publish_approved_model_safe(self.base)
            return True

    def fit_and_validate(self, request, run, *, title, **kwargs):
        from src.proj import Save
        from src.res.model.core.model_path import ModelPath

        model = ModelPath(self.base)
        trainer = run(base_path=model, stage=0, resume=1, selection=0, short_test=False, use_data='both',
                      start=request.get('training_start', request['start']), end=request['end'],
                      override={'model.end_date': request['end']}, title=title, lifecycle_repair=True, **kwargs)
        Save.async_wait_all(raise_first_error=True, caller_name='ModelLifecycle.fit_and_validate')
        requested_dates = set(map(int, request['nodes']))
        missing = requested_dates.difference(trainer.data.model_date_list)
        if missing:
            raise ValueError(f'Trainer omitted requested model dates: {sorted(missing)}')
        expected = [(d, int(n)) for d in sorted(requested_dates) for n in trainer.config.model_num_list]
        manifest = ModelManifest.read(self.manifest_file)
        legacy = self.state.get('legacy')
        if not expected or any(not self._compatible(trainer.config, n, d, manifest, legacy) for d, n in expected):
            raise ValueError('Production artifact coverage is incomplete')
        try:
            self._validate_predictions(model, trainer, expected)
        except ValueError:
            # A partial saved evaluation can otherwise be skipped on every resume.
            self.invalidate_evaluation()
            raise
        return trainer

    @staticmethod
    def _validate_predictions(candidate, trainer, expected: list[tuple[int, int]]) -> None:
        from src.proj import Load
        import numpy as np
        if not len(trainer.data.test_full_dates):
            return  # No out-of-sample date exists for this first node yet.
        folder = candidate.snapshot('pred_recorder', 'preds')
        coverage: dict[tuple[int, int, str], set[int]] = {}
        for file in folder.glob('*.feather'):
            frame = Load.df(file)
            if frame.empty or not np.isfinite(frame['pred'].to_numpy()).all():
                raise ValueError('Production predictions are empty or non-finite')
            distinct = frame[['model_date', 'model_num', 'submodel', 'date']].drop_duplicates()
            for node, number, submodel, date in distinct.to_numpy():
                coverage.setdefault((int(node), int(number), str(submodel)), set()).add(int(date))
        if not coverage:
            raise ValueError('No production evaluation predictions')
        test_dates = set(map(int, trainer.data.test_full_dates))
        observed = set().union(*coverage.values())
        if not test_dates.issubset(observed):
            raise ValueError('Production prediction dates are incomplete')
        for date, number in expected:
            end = trainer.data.next_model_date(date)
            required_dates = {d for d in test_dates if date < d <= end}
            for submodel in trainer.config.submodels:
                if not required_dates.issubset(coverage.get((date, number, submodel), set())):
                    raise ValueError(f'Missing evaluated model dates: {number}/{date}/{submodel}')
