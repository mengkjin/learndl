"""Track maintenance worklist outcomes and publish deduplicated notifications."""
from __future__ import annotations

__all__ = ['StageContract', 'Job', 'ready', 'finish_empty', 'failure', 'deliver', 'run_continuous', 'run_work', 'nightly_jobs',
           'nightly_idle', 'timeout', 'reconcile_continuous', 'continuous_wait_reason']

from collections.abc import Callable
from contextlib import closing, nullcontext
from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
import time
from typing import NamedTuple, NotRequired, TYPE_CHECKING, TypedDict

import yaml

from src.ops.financial_replay_admission import JOB_KEY, VALUES_HOLD, WAITING_FOR_BASELINE, baseline_ready
from src.ops.history_control import CONSUMERS, GENERATION, HOLD, HT_KEY, JOINT, JOINT_COMPUTE, compute_wait_reason, release_id
from src.ops.mail_policy import routine_maintenance
from src.ops.paths import ROOT
from src.ops.scheduling.config import read_yaml, runtime_dir
from src.ops.scheduling.data_maintenance import TASK, Checkpoint, MaintenanceYield, checkpoint, report

if TYPE_CHECKING:
    from src.ops.maintenance_logs import NightCapture
    from src.ops.maintenance_stages import StageReports

_NIGHT = 'nightly_maintenance'
_ID = re.compile(r'[a-z][a-z0-9_]*')


class StageContract(TypedDict):
    revision: str
    after: list[str]
    local_only: NotRequired[bool]


class Job(NamedTuple):
    identity: str
    revision: str
    handler: str
    after: tuple[str, ...] = ()
    stages: dict[str, StageContract] | None = None
    ranges: list[list[int]] | None = None

    @property
    def key(self) -> str:
        return f'{self.identity}/{self.revision}'


def _declarations():
    return read_yaml(ROOT / 'configs/automation/continuous.yaml')


def _continuous(config=None):
    def contract(value):
        stage = StageContract(revision=value['revision'], after=sorted(value.get('after', [])))
        if value.get('local_only', False):
            stage['local_only'] = True
        return stage

    rows = (config or _declarations())['tasks']
    jobs = [Job(row['id'], row['revision'], row['handler'], tuple(row.get('after', ())),
                {key: contract(value) for key, value in row.get('stages', {}).items()},
                row.get('ranges', [])) for row in rows]
    prior = set()
    for job in jobs:
        if (job.identity in prior or not _ID.fullmatch(job.identity) or not _ID.fullmatch(job.revision)
                or not set(job.after) <= prior or not job.handler.startswith('src.') or job.handler.count(':') != 1):
            raise ValueError(f'Invalid continuous maintenance declaration: {job}')
        prior.add(job.identity)
    return jobs


def nightly_jobs(names):
    moved = {'minute_downstream', 'factor_formula_repair'}
    revisions = read_yaml(ROOT / 'configs/automation/nightly.yaml').get('revisions', {})
    return [Job(name, revisions.get(name, 'history_v1'), '') for name in names if name not in moved]


def nightly_idle(names):
    jobs = nightly_jobs(names)
    with closing(_db()) as db:
        row = db.execute('SELECT state FROM channel_state WHERE channel=?', (_NIGHT,)).fetchone()
        return bool(row and row[0] == 'idle:' + ','.join(job.key for job in jobs))


def _db():
    path = runtime_dir() / 'data-maintenance' / 'work.sqlite'
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS maintenance_nights (
            day TEXT PRIMARY KEY, deadline REAL, plan TEXT, run TEXT, result TEXT, closed INT DEFAULT 0);
        CREATE TABLE IF NOT EXISTS night_clock (day TEXT, slots TEXT, pending TEXT, tz TEXT, cutoff TEXT, grace INT);
        CREATE TABLE IF NOT EXISTS pit_notice_state (
            scope TEXT PRIMARY KEY, candidates TEXT NOT NULL, hits INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS notice_logs (id TEXT PRIMARY KEY, path TEXT);
        CREATE TABLE IF NOT EXISTS notice_context (
            id TEXT PRIMARY KEY, created REAL, started REAL, source TEXT);
        CREATE TABLE IF NOT EXISTS notice_recent_stages (id TEXT PRIMARY KEY, available REAL);
        CREATE TABLE IF NOT EXISTS continuous_manifest (singleton INT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS continuous_stages (
            key TEXT PRIMARY KEY, state TEXT, progress INT DEFAULT 0, reported INT DEFAULT 0,
            reported_at REAL, position TEXT);
        CREATE TABLE IF NOT EXISTS continuous_log (singleton INT PRIMARY KEY, segment TEXT);
        CREATE TABLE IF NOT EXISTS work (
            channel TEXT, job TEXT, status TEXT, detail TEXT, retry REAL, PRIMARY KEY(channel,job));
        CREATE TABLE IF NOT EXISTS notices (
            id TEXT PRIMARY KEY, channel TEXT, status TEXT, detail TEXT, smtp INT, sent INT DEFAULT 0);
        CREATE TABLE IF NOT EXISTS channel_state (
            channel TEXT PRIMARY KEY, state TEXT, sequence INT);
    """)
    return db


def _states(db, channel):
    return {key: (status, detail, retry) for key, status, detail, retry in db.execute(
        'SELECT job,status,detail,retry FROM work WHERE channel=?', (channel,))}


def _remaining(jobs, states):
    done = {job.identity for job in jobs if states.get(job.key, ('',))[0] == 'complete'}
    replay = next((job for job in jobs if job.key == JOB_KEY), None)
    joint = next((job for job in jobs if job.identity == JOINT), None)
    publication = ''
    if joint:
        from src.proj import PATH

        publication = release_id(PATH.lc_machine)
        for job in jobs:
            if job.identity in (JOINT, *CONSUMERS) and (not publication or
                    states.get(job.key, ('', ''))[1] != publication):
                done.discard(job.identity)
    exclusive = resumed = held = False
    if replay and replay.identity not in done and set(replay.after) <= done:
        from src.proj import PATH

        root = PATH.lc_machine / 'financial_version_replays' / 'v4'
        held = (root / VALUES_HOLD).exists() or (root / 'values-handoff.json').exists()
        exclusive = ((root / 'focus-v4').is_file() and baseline_ready(PATH.lc_machine)
                     and not (root / 'computed.json').exists() and not (root / 'stop').exists())
        resumed = exclusive and not (root / 'paused.json').exists()

    def retry_at(job):
        if job.identity == JOINT_COMPUTE:
            from src.proj import PATH

            if compute_wait_reason(PATH.lc_machine / 'financial_version_replays' / GENERATION):
                return float('inf')
        if job.identity == JOINT and not publication:
            return float('inf')
        if job.key == HT_KEY and states.get(job.key, ())[:2] == ('paused', HOLD):
            return float('inf')
        if (held and job.key == JOB_KEY) or (exclusive and job.key != JOB_KEY):
            return float('inf')
        if not set(job.after) <= done:
            return float('inf')
        status, detail, retry = states.get(job.key, ('', '', 0.))
        if resumed and job.key == JOB_KEY and status == 'paused':
            return 0.
        if job.key == JOB_KEY and status == 'waiting on data' and detail == WAITING_FOR_BASELINE:
            from src.proj import PATH

            if baseline_ready(PATH.lc_machine):
                return 0.
        return retry

    # A published successor retires the old queue item without forging a complete v4 receipt.
    return {job.key: retry_at(job) for job in jobs if job.identity not in done
            and not (job.key == JOB_KEY and held and JOINT in done)}


def reconcile_continuous(commit):
    from src.ops.maintenance_stages import reconcile

    config = _declarations()
    reconcile(_continuous(config), config.get('mechanism', 1), commit)


def ready(channel):
    with closing(_db()) as db:
        return _remaining(_continuous(), _states(db, channel))


def continuous_wait_reason(identity: str) -> str | None:
    """Check a single job's current receipt without creating or reconciling the maintenance ledger."""
    from src.ops.maintenance_stages import SCHEMA, _tasks

    waiting = f'Waiting for continuous maintenance [{identity}]'
    try:
        config = _declarations()
        jobs = _continuous(config)
        target = next((job for job in jobs if job.identity == identity), None)
        if target is None:
            return f'{waiting}: unknown task in continuous.yaml'
        path = runtime_dir() / 'data-maintenance' / 'work.sqlite'
        if not path.is_file():
            return f'{waiting}: no ledger'
        joint = next((job for job in jobs if job.identity == JOINT), None)
        # Reconciliation can invalidate a receipt without changing the job revision.
        # Read both parts in one snapshot, even while the maintenance worker is active.
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=.2)) as db:
            row = db.execute("""
                SELECT m.value, w.status, w.detail, j.status, j.detail FROM continuous_manifest m
                LEFT JOIN work w ON w.channel=? AND w.job=?
                LEFT JOIN work j ON j.channel=w.channel AND j.job=? WHERE m.singleton=1
            """, (TASK, target.key, joint.key if joint else None)).fetchone()
        if not row or row[1] != 'complete':
            return f'{waiting}: {row and row[1] or "pending"}'
        if identity in CONSUMERS and joint:
            from src.proj import PATH

            if not row[2] or row[3:] != ('complete', row[2]) or row[2] != release_id(PATH.lc_machine):
                return f'{waiting}: no matching joint production release'
        manifest = json.loads(row[0])
        if (not isinstance(manifest, dict) or manifest.get('schema') != SCHEMA
                or manifest.get('mechanism') != config.get('mechanism', 1)):
            return f'{waiting}: maintenance manifest not reconciled'
        # Parents are declared before children. Unrelated tasks and code-only updates
        # must not block a receipt that still covers the requested data.
        required = {identity}
        for job in reversed(jobs):
            if job.identity in required:
                required.update(job.after)
        recorded = manifest.get('tasks')
        for name, contract in _tasks(jobs).items():
            if name in required and (not isinstance(recorded, dict) or recorded.get(name) != contract):
                return f'{waiting}: changed maintenance plan for {name}'
    except (OSError, sqlite3.Error, yaml.YAMLError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return f'{waiting}: {exc}'
    return None


def _event(db, channel, status, detail, smtp, key, *, log=None, started=None, source=None):
    identity = sha256(f'{channel}:{key}'.encode()).hexdigest()
    if log and Path(log).name == log and not db.execute('SELECT 1 FROM notices WHERE id=?', (identity,)).fetchone():
        from src.ops.maintenance_logs import conflict_summary
        summary = conflict_summary(runtime_dir() / 'data-maintenance' / 'segments' / log, db=db)
        if summary:
            detail = f'{summary}\n{detail}'
    if routine_maintenance(channel, status, detail):
        smtp = False
    db.execute('INSERT OR IGNORE INTO notices(id,channel,status,detail,smtp) VALUES (?,?,?,?,?)',
               (identity, channel, status, detail, int(smtp)))
    db.execute('INSERT OR IGNORE INTO notice_context VALUES (?,?,?,?)', (identity, time.time(), started, source))
    if channel == TASK and status == 'stage complete':
        db.execute('INSERT OR IGNORE INTO notice_recent_stages VALUES (?,?)', (identity, time.time() + 10))
    if log is not None:
        db.execute('INSERT OR IGNORE INTO notice_logs VALUES (?,?)', (identity, log))


def _idle(db, channel, jobs, *, email):
    state = 'idle:' + ','.join(job.key for job in jobs)
    row = db.execute('SELECT state,sequence FROM channel_state WHERE channel=?', (channel,)).fetchone()
    if not row or row[0] != state:
        sequence = row[1] + 1 if row else 1
        states = _states(db, channel)
        details = []
        for job in jobs:
            if job.key == JOB_KEY and states.get(job.key, ('',))[0] != 'complete' and any(
                    j.identity == JOINT for j in jobs):
                details.append(f'{job.identity}: held after values, successor published')
            else:
                details.append(f'{job.identity}: {states[job.key][1]}')
        detail = '\n'.join(details) or 'No enabled work.'
        candidate = None
        if channel == TASK and jobs:
            candidate = db.execute("""
                SELECT notices.id FROM notices JOIN notice_recent_stages USING(id)
                WHERE sent=0 AND available>? ORDER BY notices.rowid DESC LIMIT 1
            """, (time.time(),)).fetchone()
        if candidate:
            db.execute("UPDATE notices SET status='stage and worklist complete',detail=detail||? WHERE id=?",
                       ('\nAll continuous maintenance work is complete.\n' + detail, candidate[0]))
            db.execute('DELETE FROM notice_recent_stages WHERE id=?', candidate)
        else:
            _event(db, channel, 'complete' if jobs else 'idle', detail, email, f'{state}:{sequence}')
        db.execute('INSERT OR REPLACE INTO channel_state VALUES (?,?,?)', (channel, state, sequence))
    report(channel, status='idle', completed=len(jobs), total=len(jobs))


def finish_empty(channel):
    with closing(_db()) as db, db:
        _idle(db, channel, _continuous(), email=False)


def failure(channel, detail):
    from src.ops.scheduling.data_maintenance import head
    with closing(_db()) as db, db:
        _event(db, channel, 'error', detail, True, f'error:{head()}:{detail}')
    report(channel, status='error', reason=detail)


def timeout(run, checkpoint_state, *, crash_logs: list[Path] | None = None):
    from src.ops.maintenance_logs import save_crash_log

    detail = (f'No safe checkpoint reached within 15 minutes. Git {run["maintenance_head"]}, run {run["id"]}.'
              f'\nLast checkpoint: {json.dumps(checkpoint_state, sort_keys=True, ensure_ascii=False)}')
    with closing(_db()) as db, db:
        archive = db.execute("SELECT detail FROM notices WHERE channel=? AND status LIKE 'stage%complete' "
                             "ORDER BY rowid DESC LIMIT 1", (TASK,)).fetchone()
        detail += '\nLast reported stage: ' + (archive[0] if archive else 'none')
        segment = save_crash_log(runtime_dir() / 'data-maintenance', run['id'], crash_logs or [])
        _event(db, TASK, 'checkpoint timeout', detail, True, f'timeout:{run["id"]}',
               log=segment, started=run.get('started_at'), source='Watchdog timeout protection')


def _mail_body(machine, task, status, detail, created, started, source):
    def stamp(value):
        return datetime.fromtimestamp(value, timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')

    lines = [f'Machine: {machine}', f'Task: {task}', f'Result: {status}']
    if source:
        lines.append(f'Source: {source}')
    if started is not None:
        lines.append(f'Start time: {stamp(started)}')
    if created is not None:
        lines.append(f'Result time: {stamp(created)}')
    return '\n'.join([*lines, '', 'Key results', detail])


def deliver(sender=None):
    from src.proj.util.web.mail_notifications import retain, retained_message
    from src.ops.maintenance_logs import html_report
    from src.proj import MACHINE, PATH
    from src.proj.util.web.emailer import Email

    send = sender or Email.send_with_smtplib
    folder = runtime_dir() / 'data-maintenance'
    with closing(_db()) as db:
        with db:
            db.execute('BEGIN IMMEDIATE')
            rows = db.execute("""
                SELECT notices.id,channel,status,detail,smtp,path,created,started,source FROM notices
                LEFT JOIN notice_logs ON notice_logs.id=notices.id
                LEFT JOIN notice_recent_stages ON notice_recent_stages.id=notices.id
                LEFT JOIN notice_context ON notice_context.id=notices.id
                WHERE sent=0 AND (available IS NULL OR available<=?) ORDER BY notices.rowid LIMIT 20
            """, (time.time(),)).fetchall()
            db.executemany('DELETE FROM notice_recent_stages WHERE id=?', ((row[0],) for row in rows))
        all_sent = True
        for identity, channel, status, detail, smtp, segment, created, started, source in rows:
            emailable = bool(smtp and MACHINE.emailable)
            try:
                message = retained_message(PATH.email_outbox, identity)
                if message is None:
                    task = channel.replace('_', ' ').title()
                    title = f'{status.title()} - {task}'
                    body = _mail_body(MACHINE.name, task, status, detail, created, started, source)
                    with TemporaryDirectory(prefix='.mail-report-', dir=folder) as temporary:
                        attachment = Path(temporary) / f'{channel}-{identity[:16]}.html'
                        html_report(folder, attachment, title, body, segment)
                        candidate = Email.message(title, body, local_only=not emailable, attachments=[attachment])
                        if not any(part.get_filename() == attachment.name for part in candidate.walk()):
                            raise OSError(f'Could not attach maintenance report {attachment.name}')
                    if not retain(PATH.email_outbox, candidate, notification_id=identity, task=channel, smtp=emailable):
                        all_sent = False
                        continue
                    message = retained_message(PATH.email_outbox, identity)
                    if message is None:
                        all_sent = False
                        continue
                if emailable:
                    sent = send(message, delivery_id=identity, archive=False)
                    Email.record_notification_smtp(identity, 'sent' if sent else 'pending')
                    if not sent:
                        all_sent = False
                        continue
            except (OSError, ValueError) as exc:
                from src.proj import Logger

                Logger.error(f'Maintenance notice {identity} could not be prepared: {exc}', vb_level=0)
                all_sent = False
                continue
            with db:
                db.execute('UPDATE notices SET sent=? WHERE id=?',
                           (1 if smtp and MACHINE.emailable else -1, identity))
    return all_sent


def run_work(channel, jobs, execute: Callable, guard, *, night=None, stages: StageReports | None = None,
             night_capture: NightCapture | None = None):
    from src.data.download.other_source.rcquant.storage import SpaceDeferred, disk_full
    from src.proj import Logger

    completed_work = False
    outcomes = []
    errors = []
    with closing(_db()) as db:
        for index, job in enumerate(jobs):
            states = _states(db, channel)
            remaining = _remaining(jobs, states)
            if remaining.get(job.key, float('inf')) > time.time():
                continue
            previous = states.get(job.key)
            with db:
                db.execute("UPDATE channel_state SET state='active' WHERE channel=?", (channel,))
            report(channel, status='running', task=job.identity, completed=len(jobs) - len(remaining), total=len(jobs))
            try:
                guard()
                if job.identity in CONSUMERS and any(j.identity == JOINT for j in jobs):
                    from src.proj import PATH

                    token = release_id(PATH.lc_machine)
                    if not token or token != states[next(j.key for j in jobs if j.identity == JOINT)][1]:
                        continue
                    status, detail = execute(job)
                    if status == 'complete':
                        if release_id(PATH.lc_machine) != token:
                            raise ValueError('Joint publication changed during verification')
                        detail = token
                else:
                    status, detail = execute(job)
            except MaintenanceYield:
                raise
            except Exception as exc:
                if isinstance(exc, SpaceDeferred) or disk_full(exc):
                    status, detail = 'space deferred', str(exc)
                else:
                    status, detail = 'error', f'{type(exc).__name__}: {exc}'
                    errors.append((job.identity, exc))
            Logger.info(f'{channel} {job.identity} {status}, {detail}', vb_level=0)
            outcomes.append(f'{job.identity}: {status} — {detail}')
            changed = not previous or previous[0] != status
            retry = 0 if status == 'complete' else time.time() + (60 if channel == _NIGHT else 900)
            stops_pass = status in ('space deferred', 'deadline deferred', 'skipped')
            if status == 'complete' and 'previously published' not in detail and not detail.startswith('no work'):
                completed_work = True
            with stages.log_lock if stages is not None else nullcontext():
                with db:
                    if job.key == HT_KEY:
                        db.execute('BEGIN IMMEDIATE')
                        if _states(db, channel).get(job.key, ())[:2] == ('paused', HOLD):
                            raise MaintenanceYield('Huatai operator hold')
                    if status not in ('deadline deferred', 'skipped'):
                        db.execute('INSERT OR REPLACE INTO work VALUES (?,?,?,?,?)',
                               (channel, job.key, status, detail, retry))
                    notify = channel != _NIGHT and status not in ('complete', 'deadline deferred', 'skipped') and (
                            changed or (status == 'error' and previous and previous[1] != detail))
                    if notify:
                        notice_detail = f'{job.identity}: {detail}'
                        key = f'{job.key}:{status}:{time.time()}'
                        if stages is not None:
                            stages.seal(db, status, notice_detail, key)
                        else:
                            _event(db, channel, status, notice_detail, True, key)
                    if night is not None:
                        from src.ops.maintenance_nights import finish

                        later = _remaining(jobs, _states(db, channel))
                        if stops_pass or not any(later.get(item.key, float('inf')) <= time.time()
                                                 for item in jobs[index + 1:]):
                            finish(db, night, jobs, '\n'.join(outcomes), previously_complete=not completed_work,
                                   capture=night_capture)
                if notify and stages is not None:
                    stages.rotate()
            if stops_pass:
                break
        remaining = _remaining(jobs, _states(db, channel))
        if not remaining:
            with db:
                _idle(db, channel, jobs, email=completed_work and channel != _NIGHT and stages is None)
        else:
            pending = _states(db, channel)
            position = ({key: guard.position[key] for key in
                         ('task', 'stage', 'item', 'checkpoint_at', 'checkpoint_count', 'work_progress',
                          'factor_replay_activity')
                         if key in guard.position} if isinstance(guard, Checkpoint) else {})
            report(channel, status='error' if errors else 'pending',
                   completed=len(jobs) - len(remaining), total=len(jobs),
                   reason='; '.join(f'{key}: {pending[key][0]} ({pending[key][1]})'
                                    for key in remaining if key in pending), **position)
    if errors:
        job_id, cause = errors[0]
        raise RuntimeError(f'{job_id}: {cause}') from cause


def run_continuous():
    from src.ops.maintenance_stages import StageReports

    lease = checkpoint()
    reports = StageReports()
    lease.stage_reports = reports
    jobs = _continuous()
    by_id = {job.identity: job for job in jobs}
    try:
        def execute(job):
            from src.proj import CALENDAR

            lease(task=job.identity, stage='initializing', item='')
            module, name = job.handler.split(':')
            handler = getattr(import_module(module), name)
            reports.job = job
            reports.parents = reports.dependency_contract(job, by_id)
            if job.identity in CONSUMERS and JOINT in by_id:
                from src.proj import PATH

                reports.parents['production'] = release_id(PATH.lc_machine)
            details = []
            scopes = reports.work_scopes(job)
            for scope in scopes:
                if scope and CALENDAR.td(scope[1]).as_int() > int(CALENDAR.updated()):
                    return 'waiting on data', f'Requested historical range {scope[0]}–{scope[1]} exceeds available dates'
                reports.scope = scope
                reports.confirmed.clear()
                status, detail = handler(lease, time.time())
                if status != 'complete':
                    return status, detail
                details.append(detail)
            return 'complete', '\n'.join(details)

        with reports.capture():
            run_work(TASK, jobs, execute, lease, stages=reports)
    except MaintenanceYield as exc:
        report(TASK, status='waiting', reason=str(exc), **lease.position)
        from src.proj.util.script import ScriptResult
        return ScriptResult.deferred(str(exc))
    finally:
        lease.close()
