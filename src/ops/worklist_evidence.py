"""Read worklist-status inputs and the corresponding on-disk training evidence over SSH."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import NotRequired, TypedDict

from src.shared.model_manifest import json_digest
from src.shared.numeric.return_version import RETURN_VERSION, report_return_version

__all__ = ['Member', 'Group', 'Snapshot', 'collect', 'local_revision']


class Member(TypedDict):
    status: str
    reason: str
    record: str
    revision: str
    run: str
    model: str
    build: str
    fingerprint: str
    finished: float
    report: str
    stamp: list[int]
    dates: list[int]


class Group(TypedDict):
    sha: NotRequired[str]
    origin: NotRequired[str]
    commit: str
    revision: str
    content: str
    members: dict[str, Member]


class Snapshot(TypedDict):
    host: str
    time: float
    files: dict[str, Group]
    errors: list[str]
    summary: dict


def _readonly(event: str, args: tuple) -> None:
    if event == 'open' and args[0] != os.devnull:
        if args[2] & (os.O_CREAT | os.O_WRONLY | os.O_RDWR | os.O_TRUNC):
            raise PermissionError(f'Probe refused write to {args[0]}')
    if event in ('os.remove', 'os.rename', 'os.chmod', 'os.rmdir', 'os.link', 'os.symlink') or (
            event == 'os.mkdir' and not os.path.isdir(args[0])):
        raise PermissionError(f'Probe refused {event}')


def _require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _time(value: str) -> float:
    when = datetime.fromisoformat(value)
    _require(when.tzinfo, 'missing time zone')
    return when.timestamp()


def _check_run(run: dict, ref: str, source: dict, saved: dict, props: dict) -> None:
    from src.res.model.lifecycle.model_properties import has_completed_fit

    rid = run['run_id']
    _require(run['status'] == 'success' and run['short_test'] is False and
             run['model_path'] == saved['model_path'] and run['requested']['schedule_name'] == ref
             and run['schedule_source'] == source, 'training history or schedule source mismatch')
    stages = run['stages']
    _require('fit' in stages and 'test' in stages and stages.index('fit') < stages.index('test'),
             'requires formal fit and test')
    test = props.get('last_test', {})
    _require(test.get('run_id') == rid and test.get('status') == 'success' and test.get('operation') == 'schedule',
             'missing or replaced last_test')
    initial = props.get('initial_training', {})
    full = initial.get('latest_full_training', initial)
    fit = props.get('resume_training', {}) if initial.get('completed_by') == rid and full.get('run_id') != rid else full
    _require(has_completed_fit(props) and fit.get('run_id') == rid and fit.get('status') == 'success'
             and fit.get('operation') == 'schedule' and (not fit.get('resumed') or initial.get('completed_by') == rid),
             'formal fit not confirmed for this run')
    for other in (props.get('resume_training'), initial.get('latest_full_training')):
        if other and other['run_id'] != rid:
            _require(_time(other['finished_at']) <= _time(fit['started_at']), 'newer fit supersedes test')
    for phase in (fit, test):
        dates = phase['date_range']
        _require(len(dates) == 2 and all(type(d) is int for d in dates) and 0 < dates[0] <= dates[1]
                 and phase['git_head'] == run['git']['head'] and phase['git_head'], 'phase coverage or Git mismatch')
    _require(_time(run['started_at']) <= _time(fit['started_at']) <= _time(fit['finished_at'])
             <= _time(test['started_at']) <= _time(test['finished_at']) <= _time(run['finished_at'])
             <= _time(saved['updated_at']) and _time(props['build']['created_at']) <= _time(fit['started_at']),
             'inconsistent build or phase times')


def _evidence(row: Member, ref: str, saved: dict, options: dict) -> None:
    from src.proj import PATH
    from src.proj.env.schedules import find_schedule_path
    from src.res.model.core.model_path import ModelPath
    from src.res.model.workflow.model_update import update_paused
    from src.res.model.config.schedule_output import validate_model_source
    from src.res.model.lifecycle.training_history import file_revision
    from src.ops.model_management.policy import check_restore
    from src.shared.file_ops import real_tree
    from src.shared.model_provenance import metadata_path, read_properties, validate_build
    from src.shared.model_report import ReportReader, resolve_report

    ids = saved['training_run_ids']
    _require(isinstance(ids, list) and len(ids) == 1 and re.fullmatch('[0-9a-f]{32}', ids[0]),
             'missing or ambiguous training runs')
    rid = row['run'] = ids[0]
    _require(saved.get('schedule_reference') == ref and saved['options'] == options and
             options.get('stage', 0) == 0 and not options.get('short_test'), 'entry options or stage mismatch')
    base = real_tree(Path(saved['model_path']))
    _require(base.parent in (PATH.model_nn, PATH.model_boost) and base.is_dir()
             and not (base / '.build-preview-only').exists(), 'missing or replaced source model')
    model = ModelPath(base)
    source = find_schedule_path(ref)
    if not source:
        raise ValueError('missing schedule')
    validate_model_source(model, source)
    props = read_properties(metadata_path(base, 'property.jsonl'))
    build = validate_build(props.get('build'))
    fp = build['fingerprint']
    row.update(model=model.full_name, build=build['name'], fingerprint=fp)
    if pin := options.get('resume_build'):
        _require(pin == dict(model=model.full_name, name=build['name'], fingerprint=fp), 'pinned build mismatch')
    check_restore(base, fp)
    _require(not update_paused(base, fp), 'build paused')
    run = json.loads(real_tree(PATH.lc_machine / 'training_history' / rid / 'run.json').read_text())
    _require(run['run_id'] == rid, 'training run ID mismatch')
    _check_run(run, ref, file_revision(source), saved, props)
    report = real_tree(resolve_report(base / 'results'))
    stat = report.stat()
    _require(_time(props['last_test']['started_at']) <= stat.st_mtime <= _time(saved['updated_at']),
             'test report outside this run')
    with ReportReader(report) as reader:
        _require(reader.sheet_names, 'empty report')
        _require(report_return_version(reader) == RETURN_VERSION, 'incompatible report return_version')
    row.update(finished=_time(run['finished_at']), report=str(report), dates=props['last_test']['date_range'],
               stamp=[stat.st_size, stat.st_mtime_ns], reason='verified')


def _signature(doc: dict) -> tuple[str, str]:
    from src.proj.env.schedules import find_schedule_path, schedule_source
    from src.res.model.lifecycle.training_history import file_revision

    def identity(rev: dict) -> tuple:
        return rev['git_commit'], rev['sha256']

    items = {}
    for ref in doc['entries']:
        source = find_schedule_path(ref)
        if not source:
            raise ValueError(f'Missing schedule {ref}')
        items[ref] = (schedule_source(source), identity(file_revision(source)))
    name = Path(doc['path']).name
    content = {key: (path, sha) for key, (path, (_, sha)) in items.items()}
    return (json_digest([name, identity(doc['revision']), items]),
            json_digest([name, doc['revision']['sha256'], content]))


def local_revision(name: str) -> tuple[str, str]:
    """Only bind an exact, locally available worklist and its schedule versions."""
    from src.ops.scheduling.worklists import load

    _, docs, errors = load()
    _require(not errors, str(errors))
    for doc in docs:
        if Path(doc['path']).stem == name and doc['entries']:
            return _signature(doc)
    raise ValueError('Missing or empty local worklist')


def _member(row: Member, worklist: dict, ref: str, options: dict) -> None:
    from src.proj.env.schedules import schedule_stem
    from src.ops.scheduling.worklist_state import WorklistState

    name = schedule_stem(ref)
    state = WorklistState(name)
    record = state.read() or {}
    row['record'] = record.get('status', 'absent')
    revisions = WorklistState.revisions(name, worklist=worklist)
    row['revision'] = json_digest(revisions)
    reason, _ = WorklistState.decision(record, revisions, force=False, resume=False)
    waiting = WorklistState.wait_reason(worklist, name, options)
    if record.get('status') == 'paused' and record.get('revisions') == revisions:
        row.update(status='paused', reason='paused')
    elif waiting:
        row.update(status='waiting', reason=waiting)
    elif reason != 'completed':
        row.update(status='pending', reason=reason)
    else:
        row['status'] = 'completed'
        _require(record['status'] == 'success' and record['schedule_name'] == name and
                 record['revisions'] == revisions, 'no matching success')
        _evidence(row, ref, record, options)


def _summary(group: Group) -> dict:
    """Use the comparison engine's sheet selection and finite-date intersection, including singleton groups."""
    from src.res.model.analytic.compare.inputs import common_dates, read_sheet
    from src.res.model.analytic.compare.statistics import ic_stats
    from src.res.model.analytic.compare.types import CompareConfig
    from src.shared.model_report import ReportReader

    selectors = {'factor_name': 'best', 'benchmark': 'market'}
    series = {}
    for ref, row in group['members'].items():
        _require(row['reason'] == 'verified', f'Missing evidence for {ref}')
        path = Path(row['report'])
        with ReportReader(path) as book:
            _require(report_return_version(book) == RETURN_VERSION, 'incompatible report return_version')
            series[ref] = read_sheet(book, 'factor@ic_curve', selectors, 'date', ['ic']).ic.dropna()
        stat = path.stat()
        _require(row['stamp'] == [stat.st_size, stat.st_mtime_ns], 'Report changed while reading')
    _require(series, 'Empty worklist')
    dates = common_dates(list(series.values()), CompareConfig())
    _require(len(dates) >= 2, 'Insufficient common IC dates')
    return dict(return_version=RETURN_VERSION, selectors=selectors, start=int(dates.min()), end=int(dates.max()),
                stats={ref: ic_stats(values.loc[dates]) for ref, values in series.items()})


def collect(summary_for: str = '') -> Snapshot:
    from src.proj import MACHINE
    from src.ops.scheduling.worklists import load

    worklist, docs, errors = load(automatic=True)
    files: dict[str, Group] = {}
    for doc in docs:
        members: dict[str, Member] = {}
        name = Path(doc['path']).stem
        group = Group(commit=doc['revision']['git_commit'], sha=doc['revision']['sha256'],
                      origin=str(doc['doc'].get('analysis_origin', '')), revision='', content='', members=members)
        files[name] = group
        try:
            group['revision'], group['content'] = _signature(doc)
        except (ValueError, OSError) as exc:
            errors.append(f'{name}: {exc}')
        for ref, options in doc['entries'].items():
            row = Member(status='blocked', reason='', record='', revision='', run='', model='', build='',
                         fingerprint='', finished=0, report='', stamp=[], dates=[])
            members[ref] = row
            try:
                _member(row, worklist, ref, options)
            except (ValueError, TypeError, KeyError, OSError, AssertionError, AttributeError, IndexError) as exc:
                row['reason'] = f'{type(exc).__name__}: {exc}'
    summary = {}
    if summary_for:
        try:
            summary = _summary(files[summary_for])
        except (ValueError, OSError, KeyError, TypeError) as exc:
            summary = {'error': f'{type(exc).__name__}: {exc}'}
    return Snapshot(host=MACHINE.name, time=datetime.now(timezone.utc).timestamp(), files=files, errors=errors,
                    summary=summary)


if __name__ == '__main__':
    # Avoid tempfile's writable-directory probe during portalocker import.
    tempfile.tempdir = os.environ.get('TMPDIR', os.devnull)
    sys.addaudithook(_readonly)
    from src.proj import Logger

    Logger.stdout(json.dumps(collect(sys.argv[1] if len(sys.argv) > 1 else ''), ensure_ascii=False, allow_nan=False), vb_level=0)
