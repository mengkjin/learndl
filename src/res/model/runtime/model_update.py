"""Read model update gaps and advance selected builds through the normal trainer."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import datetime
from functools import cache, lru_cache
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from src.proj import CALENDAR, Const, Logger
from src.res.model.runtime.config import ModelConfig
from src.res.model.runtime.core import ModelPath
from src.res.model.runtime.lifecycle import ModelLifecycle
from src.res.model.runtime.prediction_scores import evaluation_score_names
from src.res.model.runtime.hidden_provenance import checkpoint
from src.res.model.runtime.hidden_source import HiddenSourceError, HiddenSourceIssue, resolve_hidden_sources
from src.res.model.runtime.resume_validation import resume_weight_paths
from src.res.model.runtime.model_properties import has_completed_fit
from src.shared.model_provenance import metadata_path, read_properties
from src.shared.model_report import BASIC_REPORT, DETAIL_REPORT, resolve_report

__all__ = ['ModelUpdate', 'scan_model_updates', 'advance_model_update', 'automatic_model_eligible',
           'automatic_model_policy', 'model_update_session', 'update_paused']


class ModelUpdate(TypedDict):
    model: str
    build: str
    production: bool
    target: int
    limiting_dates: dict[str, int]
    ready_through: int
    missing_nodes: list[int]
    missing_tests: list[int]
    pending_metrics: list[int]
    gap_sessions: int
    reason: str
    training_start: NotRequired[int]
    input_issues: NotRequired[list[dict]]
    recheck_data: NotRequired[bool]
    resume_verified: NotRequired[bool]


def model_update_session() -> int:
    return _prior_session()


def _prior_session() -> int:
    yesterday = CALENDAR.today(offset=-1)
    return int(CALENDAR.td(yesterday))


@cache
def _input_end(input_key: str, frame: Literal['fit', 'predict'], updated: int) -> int | None:
    """Use mmap index dates when available. Leave old dense inputs to the trainer."""
    from src.data.util import DataBlock
    from src.proj import Load

    path = DataBlock.path_preprocess(input_key, frame)
    if not path.is_dir() or path.suffix != '.mmap':
        return None
    dates = Load.mmap(path, values=False, index=True)['index']['date']
    return min(updated, int(max(dates))) if len(dates) else None


@lru_cache(maxsize=1024)
def _read_dates(path: Path, _stamp: tuple[int, int], submodels: tuple[str, ...]) -> tuple[int, ...]:
    import pandas as pd

    pairs = pd.read_feather(path, columns=['date', 'submodel']).drop_duplicates()
    counts = pairs[pairs.submodel.isin(submodels)].groupby('date').size()
    return tuple(map(int, counts.index[counts == len(submodels)]))


def _test_coverage(base: Path, submodels: list[str], numbers: list[int],
                   receipt: dict) -> dict[tuple[int, int], set[int]]:
    evidence = receipt['coverage'] if receipt.get('submodels') == sorted(submodels) else {}
    coverage = defaultdict(set)
    for path in (base / 'snapshot/pred_recorder/preds').glob('*.feather'):
        if path.name.startswith('.') or path.is_symlink():
            continue
        number, node, _, _ = map(int, path.stem.split('.'))
        if number not in numbers:
            continue
        entry = evidence.get(path.relative_to(base).as_posix(), {})
        stat = path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
        if entry.get('stamp') == list(stamp):
            dates = entry['dates']
        else:
            dates = _read_dates(path, stamp, tuple(submodels))
        coverage[number, node].update(map(int, dates))
    return dict(coverage)


@lru_cache(maxsize=256)
def _complete_metric_dates(path: Path, _stamp: tuple[int, int], numbers: tuple[int, ...],
                           submodels: tuple[str, ...]) -> frozenset[int]:
    import pandas as pd
    from src.res.model.callback.test.basic import BasicTestResult

    frame = pd.read_feather(path)
    return frozenset(map(int, BasicTestResult.complete_dates(frame, numbers, submodels)))


def _metric_gaps(config: ModelConfig, base: Path, covered: list[int], receipt: dict, market: int) -> list[int]:
    if not covered:
        return []
    callbacks = config.callbackes
    basic = 'BasicTestResult' in callbacks
    detail = ('DetailedAlphaAnalysis' in callbacks
              and config.callback_kwargs.get('DetailedAlphaAnalysis', {}).get('tasks', ['factor', 't50']))
    results = base / 'results'
    stats = base / 'snapshot/basic_test/test_by_date.feather'
    basic_report = resolve_report(results, BASIC_REPORT)
    if ((basic and (not stats.is_file() or not basic_report.is_file()))
            or (detail and not resolve_report(results, DETAIL_REPORT).is_file())):
        return covered
    if not basic:
        return []

    from src.res.model.runtime.trainer.resume_evaluation import evaluation_label_state

    stat = stats.stat()
    report_stat = basic_report.stat()
    outputs = receipt.get('basic_outputs', {})
    if (outputs.get(stats.name) == [stat.st_size, stat.st_mtime_ns]
            and outputs.get(basic_report.name) == [report_stat.st_size, report_stat.st_mtime_ns]
            and set(covered).issubset(receipt.get('dates', ()))):
        pending = receipt.get('pending', [])
        if pending and evaluation_label_state(pending)[0] != receipt.get('label_state'):
            return sorted(set(pending) & set(covered))
        return []

    # Older or interrupted runs can have valid predictions without a receipt.
    # Reuse saved statistics and give forward returns their normal maturity window.
    from src.res.model.callback.test.basic import BasicTestResult
    cutoff = int(CALENDAR.td(market, -BasicTestResult.EVAL_LABEL_MATURITY))
    mature = [day for day in covered if day <= cutoff]
    if not mature:
        return []
    complete = _complete_metric_dates(stats, (stat.st_size, stat.st_mtime_ns),
                                      tuple(config.model_num_list), tuple(evaluation_score_names(config)))
    return [day for day in mature if day not in complete]


def _scan(model: ModelPath, requested: int | None, previous: int, available: int,
          cutoff: int, registration: dict | None) -> ModelUpdate:
    manager = ModelLifecycle(model.base)
    config = ModelConfig(model, stage=0, resume=1, selection=0, short_test=model.is_short_test, vb_level='never')
    config.parser_stage(0)
    production = registration is not None
    limits = {'previous_session': previous}
    if requested is None:
        limits['saved_end'] = config.model_config.end_date
        if registration and 'end' in registration:
            limits['registration_end'] = int(registration['end'])
    else:
        limits['requested'] = requested
    if not production:
        limits['project_end'] = cutoff
    target = min(limits.values())
    limits = {k: int(v) for k, v in limits.items()}
    end = int(CALENDAR.td(target))
    props = read_properties(metadata_path(model.base, 'property.jsonl'))
    build = props.get('build', {}).get('fingerprint', '')
    result = ModelUpdate(model=model.full_name, build=build, production=production, target=end,
                         limiting_dates=limits, ready_through=min(end, available), missing_nodes=[],
                         missing_tests=[], pending_metrics=[], gap_sessions=0, reason='current')
    try:
        sources = resolve_hidden_sources(model, config.input_hidden_types, phase='scan')
    except HiddenSourceError as exc:
        result['reason'] = str(exc)
        result['input_issues'] = exc.payload()
        return result
    if manager.state.get('promotion_version') and not production:
        result['reason'] = 'promotion candidate'
        return result
    registered_start = int(registration.get('start', config.beg_date)) if registration else config.beg_date
    if end < max(config.beg_date, registered_start):
        result['reason'] = 'target predates model'
        return result
    grid = CALENDAR.range(config.model_config.beg_date, end, 'td')
    config.model_config['model.end_date'] = end
    folds = config.Param.get('train.factor_sequence.folds')
    dates = [int(date) for date in grid if config.beg_date <= date]
    if not dates:
        result['reason'] = 'target predates model'
        return result
    if folds:
        nodes, tests = ModelLifecycle.fold_nodes(config, folds, dates)
        wanted = list(map(int, nodes))
        tests = list(map(int, tests))
    else:
        # Use the saved training grid and allow for pre-model lookback.
        axis = CALENDAR.range(20070101, end, 'td')
        wanted = ModelLifecycle.training_nodes(config, axis)
        tests = [date for date in dates if wanted and date > wanted[0]]
    if production:
        start, wanted = manager.registered_nodes(wanted, registered_start)
        result['training_start'] = start
        tests = [day for day in tests if day >= registered_start and wanted and day > wanted[0]]
    if sources and wanted:
        try:
            for index, source in enumerate(sources, 1):
                checkpoint(model, source, min(wanted), phase='scan', index=index)
        except HiddenSourceError as exc:
            result.update(reason=str(exc), input_issues=exc.payload())
            return result
    required = manager.required_weights(config)

    def has_weights(number: int, node: int, submodel: str) -> bool:
        stats = manager.file_stats(number, node, submodel)
        return all(stats.get(name, [0])[0] > 0 for name in required)

    missing = [node for node in wanted if any(not has_weights(number, node, submodel)
               for number in config.model_num_list for submodel in config.submodels)]
    if not any(model.archive().glob('*/*/*/*.pt')):
        result['reason'] = 'no completed training'
        return result
    from src.res.model.runtime.trainer.resume_evaluation import EvaluationResume

    state = EvaluationResume.read_state(model.base)
    receipt = state if state.get('version') == 2 and isinstance(state.get('coverage'), dict) else {}
    changed_after = min((node for node, number in EvaluationResume.pending_nodes(state)
                         if number in config.model_num_list), default=99991231)
    coverage = _test_coverage(model.base, evaluation_score_names(config), config.model_num_list, receipt) if tests else {}
    missing_tests = []
    for day in tests:
        index = bisect_left(wanted, day) - 1
        if index >= 0 and (day > changed_after or any(day not in coverage.get((number, wanted[index]), ())
                                                      for number in config.model_num_list)):
            missing_tests.append(day)
    if receipt.get('pending'):
        result['recheck_data'] = True
    pending_metrics = _metric_gaps(config, model.base, sorted(set(tests) - set(missing_tests)), receipt, available)
    if state.get('state') == 'writing' and tests and not missing_tests and not pending_metrics:
        pending_metrics = tests[-1:]  # A report or account may still be awaiting publication.
    # A missing fit node counts by how long the node is overdue, including its due day.
    fit_gap = len(CALENDAR.range(missing[0], end, 'td')) if missing else 0
    reason = 'due' if missing or missing_tests or pending_metrics else 'current'
    ready_through = available
    if reason == 'due':
        if config.model_config.input_type == 'data':
            for key in config.model_config.input_data_types:
                horizons = [_input_end(key, frame, available) for frame in ('fit', 'predict')]
                known = [value for value in horizons if value is not None]
                if known:
                    ready_through = min(ready_through, max(known))
        if not any(day <= ready_through for day in (*missing, *missing_tests, *pending_metrics)):
            reason = 'waiting for model inputs'
    result.update(missing_nodes=missing, missing_tests=missing_tests, pending_metrics=pending_metrics,
                  gap_sessions=max(fit_gap, len(set(missing_tests) | set(pending_metrics))),
                  reason=reason, ready_through=min(end, ready_through))
    # Test-only work can advance while a later training node waits for data.
    # Ordinary fit resumes validate every materialized date, even off-grid dates.
    if not production and any(node <= result['ready_through'] for node in missing):
        try:
            resume_weight_paths(model.archive(), config)
        except FileNotFoundError as exc:
            issue = HiddenSourceIssue('incomplete_checkpoint', model.full_name, build, 'scan', str(exc),
                                      'Restore the verified checkpoint for this build or retire it and train a new build')
            result.update(reason=str(exc), input_issues=HiddenSourceError(issue).payload())
        else:
            result['resume_verified'] = True
    return result


def update_paused(base: Path, fingerprint: str) -> bool:
    import json

    try:
        marker = json.loads(metadata_path(base, 'auto_update_pause.json').read_text())
    except FileNotFoundError:
        return False
    return bool(fingerprint and marker['build'] == fingerprint)


def automatic_model_policy(model: ModelPath) -> bool:
    """Structural dependency discovery also runs before the first fit finishes."""
    policy = Const.Model.non_production_updates
    return (model.module_type in ('nn', 'boost')
            and (not model.is_short_test or bool(policy.get('include_short_test', False)))
            and model.model_module not in policy.get('exclude_modules', ())
            and model.full_name not in policy.get('exclude', ()))


def _automatic_status(model: ModelPath) -> str | None:
    if not automatic_model_policy(model):
        return 'excluded'
    try:
        properties = read_properties(metadata_path(model.base, 'property.jsonl'))
        if update_paused(model.base, properties.get('build', {}).get('fingerprint', '')):
            return 'paused'
        return 'eligible' if has_completed_fit(properties) else 'no completed training'
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        Logger.warning(f'Cannot verify completed fit for {model.full_name}: {exc}')
        return None


def automatic_model_eligible(model: ModelPath) -> bool | None:
    """None defers the decision without retiring a queued request or resume ticket."""
    status = _automatic_status(model)
    return None if status is None else status == 'eligible'


def scan_model_updates(models: Iterable[str] | None = None, *, target: int | None = None,
                       automatic: bool = False, production_only: bool = False,
                       on_error: Callable[[str, Exception], None] | None = None) -> list[ModelUpdate]:
    """Plan model updates without writing model state or loading training features."""
    from src.res.model.model_module.application.trainer import ModelTrainer

    if target is not None:
        datetime.strptime(str(target), '%Y%m%d')
        if automatic:
            raise ValueError('Automatic updates use the saved model deadline')
    policy = Const.Model.non_production_updates
    previous = model_update_session()
    available = int(CALENDAR.updated())
    _input_end.cache_clear()
    registrations = ModelLifecycle.registrations()
    registered = {Path(row['base']): row for row in registrations}
    names = (models if models is not None else
             [row['name'] for row in registrations] if production_only
             else ModelTrainer.available_models(include_short_test=not automatic or bool(policy.get('include_short_test', False))))
    results = []
    for name in dict.fromkeys(names):
        production = False
        try:
            model = ModelPath(name)
            production = model.base in registered
            if automatic and production:
                continue
            if automatic:
                status = _automatic_status(model)
                if status in ('paused', 'excluded'):
                    continue
                if status is None:
                    from src.ops.scheduling.model_update_health import AutomaticUpdateWaiting
                    raise AutomaticUpdateWaiting(f'Cannot verify completed fit for {name}')
                if status == 'no completed training':
                    # Keep the hourly candidate check alive across a successful formal resume.
                    results.append(ModelUpdate(model=model.full_name, build='', production=False, target=previous,
                                               limiting_dates={}, ready_through=0, missing_nodes=[], missing_tests=[],
                                               pending_metrics=[], gap_sessions=0, reason='no completed training'))
                    continue
            if model.module_type not in ('nn', 'boost') or not model.conf_file('model').is_file():
                if models is not None or (production_only and model.requires_fit):
                    raise ValueError('No saved NN or boost model configuration')
                continue
            results.append(_scan(model, target, previous, available, int(policy['end_date']), registered.get(model.base)))
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            Logger.warning(f'Cannot inspect model {name}: {exc}')
            if on_error is not None:
                on_error(name, exc)
            results.append(ModelUpdate(model=name, build='', production=production, target=0,
                                       limiting_dates={}, ready_through=0, missing_nodes=[], missing_tests=[],
                                       pending_metrics=[], gap_sessions=0, reason=f'Cannot inspect model: {exc}'))
    return results


def advance_model_update(plan: ModelUpdate, *, target: int | None = None,
                         automatic: bool = False, test_plot: bool = False,
                         test_only: bool = False) -> dict:
    """Recheck the selected build under its lock, then advance only due work."""
    from src.ops.scheduling import training_scheduler
    from src.ops.scheduling.cuda_health import require_training_cuda
    from src.proj import MACHINE
    from src.res.model.model_module.application.trainer import ModelTrainer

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
