"""Lock model builds, apply training budgets, and read registration and checkpoint state."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path
from threading import local
from typing import Any
from collections.abc import Iterator, Mapping, Sequence

import portalocker
import yaml

from src.shared.model_manifest import json_digest as _digest
from src.shared.model_provenance import METADATA_PATHS, metadata_path
from src.res.model.config.status_logger import rename_status_callback

__all__ = ['LifecycleState']


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'Expected mapping: {path}')
    return value


def _write(path: Path, value: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('w') as stream:
            if path.suffix == '.yaml':
                yaml.safe_dump(dict(value), stream, allow_unicode=True, sort_keys=False)
            else:
                json.dump(value, stream, ensure_ascii=False, indent=2, default=str)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _checksum(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _target_digest(target: Mapping) -> str:
    # The logger rename is operational and must preserve existing approvals.
    return _digest(rename_status_callback(target, legacy=True))


class LifecycleState:
    """One model's policy. Runtime dictionaries contain serialized config values."""

    STAGES = ('exploration', 'validation', 'production')
    _locks = local()

    def __init__(self, base: Path):
        self.base = Path(base)
        self.file = metadata_path(self.base, 'lifecycle.yaml')
        self.target_file = self.base / 'configs/production.yaml'
        self.manifest_file = metadata_path(self.base, 'model_manifest.json')

    @property
    def state(self) -> dict[str, Any]:
        state = _read(self.file)
        if state.get('stage') == 'production' and not self.is_registered():
            return state | {'stage': 'exploration', 'budget': state.get('budget', {}) | {'enabled': False, 'mode': 'full'}}
        return state

    def is_registered(self) -> bool:
        return any(row['base'] == str(self.base) for row in self.registrations())

    @contextmanager
    def lock(self, *, existing_only: bool = False) -> Iterator[None]:
        # Daily repair and its synchronous trainer share the same model directory.
        owned = self._locks.__dict__.setdefault('owned', set())
        key = (os.getpid(), self.base.resolve())
        if key in owned:
            yield
            return
        if not existing_only:
            self.base.mkdir(parents=True, exist_ok=True)
        with portalocker.Lock(str(self.base / '.lifecycle.lock'), timeout=0):
            owned.add(key)
            try:
                yield
            finally:
                owned.remove(key)

    def save(self, **changes) -> None:
        state = self.state | changes
        _write(self.file, state)
        path = self.base / 'logs/lifecycle.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        from datetime import datetime, timezone
        with path.open('a') as stream:
            stream.write(json.dumps({'time': datetime.now(timezone.utc).isoformat(), **changes}, default=str) + '\n')

    @staticmethod
    def snapshot(config) -> dict[str, Any]:
        return {'model': dict(config.model_config.Param),
                'algo': dict(config.algo_config.Param),
                'boost_head': dict(config.boost_head_config.Param) if config.boost_head_config else None}

    @staticmethod
    def semantic(snapshot: Mapping) -> dict[str, Any]:
        ignored = {'model.name', 'model.beg_date', 'model.end_date', 'model.interval',
                   'model.interval.nn', 'model.interval.boost'}
        model = {k: v for k, v in snapshot['model'].items()
                 if k not in ignored and not k.startswith(('env.verbosity', 'model.resuming_options',
                                                           'train.torch_compile'))}
        module = str(model.get('model.module', ''))
        if module in ('nn', 'boost'):
            module = str(model.get(f'model.module.{module}', module))
        model['model.module'] = module.split('@')[-1]
        return {'model': rename_status_callback(model, legacy=True), 'algo': snapshot['algo'], 'boost_head': snapshot.get('boost_head'),
                'dependencies': snapshot.get('dependencies', {})}

    @classmethod
    def validate_entry(cls, config) -> None:
        manager = cls(config.base_path.base)
        from src.ops.scheduling.training_maintenance import remote_worklist_active

        if remote_worklist_active() and (manager.is_registered() or manager.state.get('origin')
                                         or manager.state.get('promotion_version')):
            raise ValueError('Remote research cannot use a production model or promotion candidate')
        if config.lifecycle_promotion:
            state = manager.state
            if not (config.lifecycle_repair and config.is_resuming and not manager.is_registered()
                    and state.get('status') == 'upgrading'
                    and state.get('promotion_version') == config.lifecycle_promotion):
                raise ValueError('Lifecycle promotion requires its active, isolated candidate')
        elif config.lifecycle_repair:
            if not (config.is_resuming and manager.is_registered() and manager.state.get('status') == 'updating'):
                raise ValueError('Production resume requires an active registered model update')
        elif 'fit' in config.queue_of_stages:
            if manager.is_registered():
                raise ValueError('Use the production update to continue a registered model')
            if manager.state.get('promotion_version'):
                raise ValueError('Use a lifecycle promotion request to modify its isolated candidate')

    @classmethod
    def dump_training_config(cls, config, kwargs: dict) -> None:
        manager = cls(config.base_path.base)
        if manager.state:
            path = config.base_path.conf_file('model')
            if not path.exists() or kwargs.get('overwrite'):
                _write(path, rename_status_callback(_read(manager.target_file)['model']))
        else:
            config.model_config.Param.dump_yaml(config.base_path.conf_file('model'), **kwargs)

    @classmethod
    def training_nodes(cls, config, available_dates) -> list[int]:
        from src.proj import CALENDAR
        anchor = config.model_config.beg_date
        grid = CALENDAR.range(anchor, config.end_date, 'td')[::config.interval]
        nodes = cls.selected_nodes(config, grid.tolist())
        available = set(int(d) for d in available_dates)
        if 'fit' not in config.queue_of_stages:
            return [d for d in nodes if d in available]
        return [d for d in nodes if cls.fit_sample_cutoff(config, d) in available]

    @staticmethod
    def fit_sample_cutoff(config, model_date: int) -> int:
        """Last inclusive sample day, measured from the model day on the trading calendar."""
        from src.proj import CALENDAR
        return int(CALENDAR.td(model_date, -1 - config.skip_horizon))

    @staticmethod
    def training_options(mode: str | None = None, options: Mapping | None = None) -> dict[str, Any]:
        """Validate exploration controls shared by scripts, worklists and configuration."""
        if options is not None and not isinstance(options, Mapping):
            raise ValueError('lifecycle options must be a mapping')
        result = dict(options or {})
        unknown = set(result) - {'mode', 'step', 'max_epoch', 'window'}
        if unknown:
            raise ValueError(f'Unknown lifecycle training options: {sorted(unknown)}')
        if mode is not None and mode != 'auto':
            if 'mode' in result and result['mode'] != mode:
                raise ValueError('Conflicting training_mode and lifecycle.mode')
            result['mode'] = mode
        if 'mode' in result and result['mode'] not in ('auto', 'quick', 'sparse', 'full'):
            raise ValueError('Training mode must be auto, quick, sparse or full')
        for key in ('step', 'max_epoch', 'window'):
            if key in result and (isinstance(result[key], bool) or not isinstance(result[key], int) or result[key] < 1):
                raise ValueError(f'lifecycle.{key} must be a positive integer')
        return result

    @staticmethod
    def budget_mode(budget: Mapping) -> str:
        return str(budget.get('mode', 'quick' if budget.get('enabled') else 'full'))

    def invalidate_evaluation(self) -> None:
        """Archive derived outputs before a budget change invalidates their routing."""
        import tarfile
        paths = [self.base / 'snapshot' / name for name in ('pred_recorder', 'basic_test', 'detailed_alpha')]
        paths.append(self.base / 'results')
        paths = [path for path in paths if path.exists()]
        if not paths:
            return
        folder = self.base / 'snapshot'
        folder.mkdir(parents=True, exist_ok=True)
        archive = folder / f'lifecycle_previous_evaluation.{uuid.uuid4().hex}.tar'
        temporary = archive.with_suffix('.tmp')
        try:
            with tarfile.open(temporary, 'w') as stream:
                for path in paths:
                    stream.add(path, arcname=str(path.relative_to(self.base)))
            os.replace(temporary, archive)
        finally:
            temporary.unlink(missing_ok=True)
        for path in paths:
            shutil.rmtree(path)

    @classmethod
    def prepare(cls, config) -> None:
        """Called after path selection and before dumping configs or callbacks."""
        if config.module_type not in ('nn', 'boost') or config.is_null_model:
            return
        manager = cls(config.base_path.base)
        state = manager.state
        if (not state and not config.model_config.schedule_name and not config.short_test
                and not config.base_path.conf_file('model').exists() and not config.input_hidden_types):
            return
        if not state:
            # Existing directories retain their historical budget until explicitly enabled.
            legacy = config.base_path.conf_file('model').exists()
            manual_full = not config.model_config.schedule_name and not config.short_test

            target = cls.snapshot(config)
            _write(manager.target_file, target)
            manager.save(schema_version=1, stage='exploration', status='legacy' if legacy else 'pending',
                         legacy=legacy, short_test=config.short_test, target_version=_target_digest(target),
                         budget={'enabled': not legacy and not config.short_test and not manual_full,
                                 'mode': ('quick' if config.module_type == 'nn' else 'sparse') if not legacy and not config.short_test and not manual_full else 'full',
                                 'max_epoch': 20, 'window': 1200, 'step': 2})
            state = manager.state
        if state.get('short_test') and state.get('stage') != 'exploration':
            raise ValueError('Short-test models cannot be promoted')
        requested = dict(config.lifecycle_options)
        if requested.get('mode') == 'auto':
            requested.pop('mode')
        if requested and not config.short_test:
            if state.get('stage') != 'exploration':
                raise ValueError('Exploration training options cannot modify validation/production models')
            budget = dict(state.get('budget', {}))
            mode = requested.pop('mode', cls.budget_mode(budget))
            budget.update(requested, mode=mode, enabled=mode != 'full')
            if budget != state.get('budget'):
                if 'fit' not in config.queue_of_stages:
                    raise ValueError('Changing exploration budget requires a fitting run')
                with manager.lock():
                    manager.invalidate_evaluation()
                    manager.save(budget=budget, status='needs_training')
                state = manager.state
        budget = state.get('budget', {})
        if state.get('stage') == 'exploration' and budget.get('enabled') and not config.short_test:
            for key in ('step', 'max_epoch', 'window'):
                value = budget.get(key, {'step': 2, 'max_epoch': 20, 'window': 1200}[key])
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f'Invalid lifecycle budget {key}: {value}')
            if config.module_type == 'nn' and cls.budget_mode(budget) == 'quick':
                if config.max_epoch > budget.get('max_epoch', 20):
                    config.model_config['train.max_epoch'] = budget.get('max_epoch', 20)
                if config.window > budget.get('window', 1200):
                    config.model_config['model.window'] = budget.get('window', 1200)
        config.value_dict['lifecycle'] = manager
        config.value_dict['lifecycle_budget'] = dict(budget)

    @classmethod
    def selected_nodes(cls, config, dates: Sequence[int]) -> list[int]:
        manager = cls(config.base_path.base)
        state = manager.state
        budget = config.value_dict.get('lifecycle_budget', state.get('budget', {}))
        step = (budget.get('step', 2)
                if state.get('stage') == 'exploration' and budget.get('enabled')
                and not config.short_test else 1)
        return [int(date) for date in dates[::step] if config.beg_date <= date <= config.end_date]

    @classmethod
    def fold_nodes(cls, config, folds: list, dates):
        from src.res.model.data.factor_sequence_plan import validate_folds
        import numpy as np
        wanted = set(int(d) for d in dates[1:])
        scoped = [dict(fold, test=[int(d) for d in fold['test'] if int(d) in wanted]) for fold in folds]
        scoped = [fold for fold in scoped if fold['test']]
        _, test_dates = validate_folds(scoped, dates)
        selected = set(cls.selected_nodes(config, [int(fold['model_date']) for fold in folds]))
        probe = config.Param.get('train.factor_sequence.fit_nodes')
        if probe:
            if 'test' in config.queue_of_stages or selected != set(probe):
                raise ValueError('Graph LR probe requires fit-only, sparse stride 18 and the full campaign range')
        return np.asarray([fold['model_date'] for fold in scoped if fold['model_date'] in selected], dtype=int), test_dates

    @classmethod
    def compressed_split(cls, config, split: Mapping, available: set[int]) -> dict:
        state = cls(config.base_path.base).state
        result = dict(split)
        budget = config.value_dict.get('lifecycle_budget', state.get('budget', {}))
        if (state.get('stage') == 'exploration' and budget.get('enabled')
                and cls.budget_mode(budget) == 'quick'):
            for group in ('train', 'valid'):
                result[group] = [int(d) for d in split[group] if int(d) in available]
                if not result[group]:
                    raise ValueError(f'Quick window leaves no explicit {group} samples; increase lifecycle window')
        return result

    @classmethod
    def approved_path(cls, path, *, registered: bool = False):
        """Select the exact configured identity, including its optional directory index."""
        manager = cls(path.base)
        listed = manager.is_registered()
        if registered and not listed:
            raise ValueError(f'Model is not registered in prediction: {path.full_name}')
        state = manager.state
        if listed:
            updating = state.get('update_in_place') and state.get('status') in ('updating', 'failed', 'cycle_paused')
            awaiting_acceptance = (registered and state and not state.get('legacy')
                                   and (state.get('stage') != 'production' or state.get('status') == 'needs_training'))
            if updating or awaiting_acceptance:
                raise ValueError(f'Production update has not passed acceptance: {path.full_name}')
        return path

    @classmethod
    def registrations(cls) -> list[dict[str, Any]]:
        from src.proj import Const
        from src.res.model.core.directory import ModelDirectory
        strategy = Const.Model.strategies
        entries = {}
        for entry in strategy.get('prediction', {}).values():
            name = entry['name']
            path = ModelDirectory(name)
            if path.is_short_test:
                raise ValueError(f'Cannot register a short test for prediction: {name}')
            options = strategy.get('lifecycle', {}).get(name, {})
            entries[str(path.base)] = {'name': name, 'base': str(path.base), 'stage': 'production',
                                       **{key: options[key] for key in ('start', 'end') if key in options}}
        return list(entries.values())

    @classmethod
    def production_names(cls) -> set[str]:
        from src.res.model.core.directory import ModelDirectory
        return {ModelDirectory(row['name']).full_name for row in cls.registrations()}

    @staticmethod
    def catalog_stage(name: str, saved: str | None, registered: set[str], *, archived: bool):
        if name in registered and not archived:
            return 'production'
        return 'exploration' if saved == 'production' else saved

    @staticmethod
    def registered_nodes(nodes: list[int], start: int) -> tuple[int, list[int]]:
        """Keep the last node at or before registration and every node after it."""
        training_start = max((day for day in nodes if day <= start), default=start)
        return training_start, [day for day in nodes if day >= training_start]

    def portable_files(self) -> list[Path]:
        """Include approval aliases and provenance in the existing archive transport."""
        from src.res.model.core.directory import ModelDirectory
        roots = [self.base]
        if origin := self.state.get('origin_model'):
            roots.append(ModelDirectory(origin).base)
        files = []
        for root in roots:
            files.extend(root.joinpath('configs').glob('*.yaml'))
            files.extend(path for path in (
                *(metadata_path(root, name) for name in METADATA_PATHS),
                root / 'logs/lifecycle.jsonl') if path.is_file())
        return sorted(set(files))

    def weights(self, number: int, date: int, submodel: str) -> dict[str, str]:
        directory = self.base / 'archive' / str(number) / str(date) / submodel
        files = [path for path in directory.glob('*.pt') if path.name in ('state_dict.pt', 'boost_dict.pt', 'boost_head.pt')]
        return {path.name: _checksum(path) for path in files if path.stat().st_size}

    def file_stats(self, number: int, date: int, submodel: str) -> dict[str, list[int]]:
        directory = self.base / 'archive' / str(number) / str(date) / submodel
        return {file.name: [file.stat().st_size, file.stat().st_mtime_ns]
                for file in directory.glob('*.pt')
                if file.name in ('state_dict.pt', 'boost_dict.pt', 'boost_head.pt')}

    def healthy_record(self, key: str, record: Mapping) -> bool:
        number, date, submodel = key.split(':')
        if record.get('files'):
            return self.file_stats(int(number), int(date), submodel) == record['files']
        return self.weights(int(number), int(date), submodel) == record.get('weights')

    @staticmethod
    def required_weights(config) -> set[str]:
        names = {'state_dict.pt'} if config.module_type == 'nn' else {'boost_dict.pt'}
        if config.boost_head_config:
            names.add('boost_head.pt')
        return names
