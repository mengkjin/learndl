"""Produce allowlisted IC summaries and diagnostics from already persisted evidence."""
from __future__ import annotations

from collections.abc import Mapping
import math
import json
import os
from pathlib import Path
import re
from stat import S_ISREG

from src.automation.artifact_exchange.core import Config
from src.shared.file_ops import real_tree
from src.shared.model_provenance import metadata_path, read_properties
from src.shared.model_report import resolve_report

__all__ = ['ReportUnavailable', 'ic_summary', 'local_ic_summary', 'diagnostic']


class ReportUnavailable(ValueError):
    """A report cannot be produced without using inputs outside its scope."""


def _same_build(saved: dict, reference: dict) -> bool:
    return saved.get('name') == reference['build'] and saved.get('fingerprint') == reference['fingerprint']


def _server_report(reference: dict) -> Path:
    from src.proj import PATH
    from src.res.model.runtime.core.model_path import source_models

    matches = []
    for model, base, _ in source_models(PATH.model):
        if model.full_name != reference['model'] or (base / '.build-preview-only').exists():
            continue
        properties = read_properties(metadata_path(base, 'property.jsonl'))
        if _same_build(properties.get('build', {}), reference):
            if properties.get('last_test', {}).get('status') != 'success':
                raise ReportUnavailable('build_has_no_completed_test')
            matches.append(real_tree(resolve_report(real_tree(base / 'results'))))
    if len(matches) != 1:
        raise ReportUnavailable('source_build_replaced_or_unavailable')
    return matches[0]


def _local_report(config: Config, host: str, reference: dict) -> Path:
    from src.automation.artifact_exchange.model_builds import archived_builds

    matches = [folder for folder, index in archived_builds(config)
               if index['host'] == host and index['model'] == reference['model'] and
               index.get('status') == 'success' and _same_build(index['build'], reference)]
    if len(matches) != 1:
        raise ReportUnavailable('local_build_unavailable')
    return real_tree(resolve_report(real_tree(matches[0] / 'results')))


def _fingerprint(path: Path) -> tuple[int, int, int, int]:
    if not path.is_file():
        raise ReportUnavailable('saved_report_missing')
    info = path.stat()
    if not S_ISREG(info.st_mode) or not 0 < info.st_size <= 100 * 1024 * 1024:
        raise ReportUnavailable('saved_report_too_large_or_invalid')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def ic_summary(parameters: Mapping, *, config: Config | None = None, host: str = '') -> dict[str, object]:
    """Compare finite overlapping saved IC dates without running predictors or exporting raw inputs."""
    from src.res.model.analytic.compare.engine import compare_models
    from src.res.model.analytic.compare.types import CompareConfig, CompareModelSpec

    references = [parameters['left'], parameters['right']]
    resolver = _server_report if config is None else lambda ref: _local_report(config, host, ref)
    specs = [CompareModelSpec(path, name=side) for side, path in
             zip(('left', 'right'), [resolver(ref) for ref in references])]
    paths = [Path(spec.model) for spec in specs]
    before = [_fingerprint(path) for path in paths]
    options = CompareConfig(templates=('ic',), periods=('all',), start=parameters.get('start'),
                            end=parameters.get('end'), analyze_pred=False, analyze_hidden=False)
    try:
        result = compare_models(specs, config=options, display=False, generate_figures=False,
                                export=False, allow_partial=True)
    except (OSError, ValueError, KeyError):
        raise ReportUnavailable('saved_ic_unavailable') from None
    if paths != [resolver(ref) for ref in references] or before != [_fingerprint(path) for path in paths]:
        raise ReportUnavailable('source_build_changed_during_read')
    window = result.metadata.get('ic_window')
    if not window:
        diagnostic_reasons = result.diagnostics.get('reason', ())
        code = 'no_common_dates' if any('No common dates' in reason for reason in diagnostic_reasons) else (
            'saved_ic_unavailable')
        raise ReportUnavailable(code)
    rows = []
    for row, reference in zip(result.summary.to_dict('records'), references):
        metrics = {}
        for key in ('ic_mean', 'ic_std', 'ic_positive_rate'):
            value = float(row[key])
            metrics[key] = value if math.isfinite(value) else None
        rows.append({'model': reference['model'], 'build': reference['build'],
                     'fingerprint': reference['fingerprint'], **metrics})
    return {'code': 'saved_ic_summary', 'start': window['start'], 'end': window['end'],
            'common_dates': window['n_dates'], 'builds': rows, 'submodel': 'best', 'benchmark': 'market'}


def local_ic_summary(config: Config, host: str, parameters: Mapping) -> dict[str, object] | None:
    """Prefer already archived matching reports on the receiver."""
    try:
        return ic_summary(parameters, config=config, host=host)
    except ReportUnavailable as exc:
        return {'code': 'no_common_dates', 'unavailable': True} if str(exc) == 'no_common_dates' else None
    except OSError:
        return None


_LOG_MARKERS = (
    ('cuda_out_of_memory', re.compile(r'CUDA out of memory|OutOfMemoryError', re.I)),
    ('checkpoint_error', re.compile(r'checkpoint.{0,45}(?:invalid|missing|fail|error)', re.I)),
    ('configuration_error', re.compile(r'\b(?:ValueError|KeyError|TypeError|AssertionError)\b')),
    ('io_error', re.compile(r'\b(?:OSError|FileNotFoundError|PermissionError)\b')),
    ('worker_traceback', re.compile(r'^\s*Traceback \(most recent call last\)')),
    ('rollback_wait', re.compile(r'blocked_by_data_rollback|data rollback protection', re.I)),
    ('maintenance_wait', re.compile(r'waiting for (?:maintenance|installation|patch|git)', re.I)),
)


def _log(path: Path, roots: tuple[Path, ...]) -> dict[str, object]:
    path = real_tree(path)
    if not any(path.is_relative_to(real_tree(root)) for root in roots):
        raise ValueError('Log outside managed roots')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not S_ISREG(info.st_mode):
            raise ValueError('Invalid managed log')
        limit = 64 * 1024
        stream.seek(max(0, info.st_size - limit))
        lines = stream.read(limit).decode('utf-8', errors='replace').splitlines()
    # Publish event codes only. Arbitrary lines, exception arguments, credentials,
    # shell commands and file names cannot cross the artifact boundary.
    markers = [key for line in lines for key, expression in _LOG_MARKERS if expression.search(line)]
    return {'events': markers[-64:], 'omitted_lines': len(lines),
            'truncated': info.st_size > limit or len(markers) > 64}


def diagnostic(config: Config, identity: str) -> dict[str, object]:
    """Read bounded task evidence and the already sanitized host snapshot."""
    from src.automation.scheduling.config import runtime_dir
    from src.automation.scheduling.host_status import FILENAME, host_directory, read_host_status
    from src.api.task_monitor.managed import rows
    from src.proj import PATH
    from time import time

    directory = runtime_dir()
    entries = rows(directory / 'runs.sqlite', 'SELECT data FROM runs WHERE id=?', (identity,))
    if not entries:
        raise ReportUnavailable('unknown_managed_run')
    run = json.loads(entries[0][0])
    if not isinstance(run, dict):
        raise ReportUnavailable('run_record_unavailable')
    observed = read_host_status(host_directory(config.shared_root, config.source_host) / FILENAME,
                                host=config.source_host, now=time())
    host = {key: observed[key] for key in ('sampled_at', 'git', 'queue', 'resources')} if observed else None
    logs: list[dict[str, object]] = []
    if isinstance(run.get('log_path'), str):
        try:
            logs.append(_log(Path(run['log_path']), (directory, PATH.logs)))
        except (OSError, ValueError):
            logs.append({'unavailable': True})
    phase = run.get('phase')
    state = phase if phase in ('queued', 'starting', 'running', 'terminating', 'finalizing', 'complete', 'error',
                               'cancelled', 'killed', 'timed_out', 'deferred') else 'unknown'
    exit_code = run.get('returncode')
    return {'code': 'run_diagnostic', 'host': config.source_host, 'run_id': identity, 'phase': state,
            'exit_code': exit_code if type(exit_code) is int else None, 'server_status': host, 'logs': logs,
            'log_scope': 'allowlisted_event_codes', 'linked_task_count': len(rows(
                directory / 'runs.sqlite', 'SELECT task_id FROM task_links WHERE run_id=?', (identity,)))}
