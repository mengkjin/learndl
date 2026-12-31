"""Persist automatic update progress, batch membership and per-model faults."""
from __future__ import annotations

from datetime import datetime

from contextlib import closing, contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import re
import time
from typing import Iterator, Literal

from src.shared.model_update_activity import MODEL_UPDATE, is_model_update

from .run_store import RunStore, has_model_update_identity

__all__ = ['BATCH_SIZE', 'KINDS', 'MAX_BATCH_AGE', 'model_update_warnings', 'collect', 'completed_node', 'mark_phase', 'finish', 'scan_finished',
           'record_input_issues', 'resolve_inputs', 'has_success_tail', 'deliver', 'enabled_for']

# Existing runtime workers resolve this name lazily at terminal events.
enabled_for = has_model_update_identity
BATCH_SIZE = 10
MAX_BATCH_AGE = 86400
KINDS = {'model_update_success', 'model_update_error'}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_update_outbox (
    id TEXT PRIMARY KEY, body TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS model_update_nodes (
    work TEXT, stage TEXT, date INTEGER, number INTEGER,
    PRIMARY KEY(work, stage, date, number)
);
CREATE TABLE IF NOT EXISTS model_update_outcomes (
    run_id TEXT PRIMARY KEY, work TEXT, model TEXT, build TEXT,
    finished REAL, fit INTEGER, test INTEGER, batch TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS model_update_one_success
    ON model_update_outcomes(work) WHERE fit IS NOT NULL;
CREATE TABLE IF NOT EXISTS model_update_faults (
    id INTEGER PRIMARY KEY, identity TEXT, build TEXT, kind TEXT,
    opened REAL, seen REAL, occurrences INTEGER, last_run TEXT, closed REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS model_update_open_fault
    ON model_update_faults(identity) WHERE closed IS NULL;
"""
_State = tuple[RunStore, str, str]
_current: ContextVar[_State | None] = ContextVar('model_update_node_receipts', default=None)


@contextmanager
def _transaction(store: RunStore):
    with closing(store.connect()) as db, db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='model_update_outbox'").fetchone():
            db.executescript(_SCHEMA)
        db.execute('BEGIN IMMEDIATE')
        yield db


@contextmanager
def collect(store: RunStore, run: dict) -> Iterator[None]:
    token = _current.set((store, run['model_update_work_id'], run['id']) if has_model_update_identity(run) else None)
    try:
        yield
    finally:
        _current.reset(token)


def mark_phase(phase: str) -> None:
    from .gpu_accounting import record_training_phase

    record_training_phase(phase)
    if state := _current.get():
        from .recovery import record
        store, _, run_id = state
        record(store, run_id, update_phase=phase)


def completed_node(stage: Literal['fit', 'test'], date: int, number: int) -> None:
    if not (state := _current.get()):
        return
    from src.proj import Save

    store, work, _ = state
    # The recorder queues predictions asynchronously. Record the node only after its writes succeeded.
    if stage == 'test':
        Save.async_wait_all(future_group='pred_recorder', raise_first_error=True, caller_name=MODEL_UPDATE)
    else:
        Save.async_wait_all(raise_first_error=True, caller_name=MODEL_UPDATE)
    with _transaction(store) as db:
        db.execute('INSERT OR IGNORE INTO model_update_nodes VALUES (?,?,?,?)', (work, stage, date, number))


def _notice(db, identity, kind, title, body, status):
    payload = json.dumps(dict(kind=kind, title=title, detail=body, status=status))
    db.execute('INSERT OR IGNORE INTO model_update_outbox VALUES (?,?,0)', (identity, payload))


def _fault(db, build, kind, signature, model, detail, run_id, now):
    identity = sha256(json.dumps([build, kind, signature], sort_keys=True).encode()).hexdigest()
    opened = db.execute('SELECT id FROM model_update_faults WHERE identity=? AND closed IS NULL',
                        (identity,)).fetchone()
    if opened:
        db.execute('''UPDATE model_update_faults SET seen=?,
                   occurrences=occurrences + CASE WHEN ?='' THEN 0 ELSE 1 END,
                   last_run=COALESCE(NULLIF(?,''), last_run) WHERE id=?''', (now, run_id, run_id, opened[0]))
        return
    fault = db.execute('INSERT INTO model_update_faults VALUES (NULL,?,?,?,?,?,1,?,NULL)',
                       (identity, build, kind, now, now, run_id)).lastrowid
    body = f'{model}\nBuild: {build}\nStage: {kind}\n{detail}'
    if run_id:
        body += f'\nRun: {run_id}'
    _notice(db, f'{MODEL_UPDATE}:fault:{identity}:{fault}', 'model_update_error',
            f'Non-production Model Update - {model} - error', body, 'error')


def _input_faults(db, model, build, issues, run_id, now):
    present = set()
    for issue in issues:
        if issue.get('retryable') or issue.get('code') == 'retired' and not issue.get('reference'):
            continue
        expected = issue.get('expected') or {}
        source = expected.get('fingerprint') or issue.get('reference')
        signature = [issue['code'], issue.get('input_index'), source]
        kind = 'resume checkpoint' if issue.get('code') == 'incomplete_checkpoint' else 'hidden input'
        present.add(sha256(json.dumps([build, kind, signature], sort_keys=True).encode()).hexdigest())
        detail = '\n'.join(filter(None, (issue.get('reference'), issue.get('detail'), issue.get('action'))))
        _fault(db, build, kind, signature, model, detail, run_id, now)
    if present:
        db.execute("""UPDATE model_update_faults SET closed=? WHERE build=? AND kind='hidden input'
                      AND closed IS NULL AND identity NOT IN (SELECT value FROM json_each(?))""",
                   (now, build, json.dumps(sorted(present))))


def record_input_issues(store: RunStore, plan: dict) -> None:
    issues = plan.get('input_issues', [])
    if issues:
        with _transaction(store) as db:
            _input_faults(db, plan['model'], plan.get('build') or plan['model'], issues, '', time.time())


def resolve_inputs(store: RunStore, builds: list[str], *, verified_checkpoints: tuple[str, ...] = ()) -> None:
    if builds or verified_checkpoints:
        with _transaction(store) as db:
            db.execute("""UPDATE model_update_faults SET closed=? WHERE kind='hidden input'
                          AND closed IS NULL AND last_run='' AND build IN (SELECT value FROM json_each(?))""",
                       (time.time(), json.dumps(builds)))
            if verified_checkpoints:
                db.execute("""UPDATE model_update_faults SET closed=? WHERE kind='resume checkpoint'
                              AND closed IS NULL AND build IN (SELECT value FROM json_each(?))""",
                           (time.time(), json.dumps(verified_checkpoints)))


def finish(store: RunStore, run: dict, evidence: dict, detail: str) -> None:
    if not has_model_update_identity(run):
        return
    work = run['model_update_work_id']
    plan = run.get('model_plan') or {}
    model = plan.get('model') or run.get('model_update_model') or run['task']
    build = plan.get('build') or run.get('model_update_build') or model
    now = run.get('finished_at') or time.time()
    outcome = evidence.get('script_outcome')
    with _transaction(store) as db:
        inserted = db.execute('INSERT OR IGNORE INTO model_update_outcomes VALUES (?,?,?,?,?,NULL,NULL,NULL)',
                              (run['id'], work, model, build, now))
        if not inserted.rowcount:
            return
        if outcome == 'success' and run['phase'] == 'complete' and 'term_at' not in run:
            counts = dict(db.execute('SELECT stage, count(*) FROM model_update_nodes WHERE work=? GROUP BY stage',
                                     (work,)))
            db.execute('UPDATE OR IGNORE model_update_outcomes SET fit=?, test=? WHERE run_id=?',
                       (counts.get('fit', 0), counts.get('test', 0), run['id']))
            db.execute('UPDATE model_update_faults SET closed=? WHERE build=? AND closed IS NULL', (now, build))
            _seal(db, now)
        elif issues := evidence.get('input_issues'):
            _input_faults(db, model, build, issues, run['id'], now)
        elif run['phase'] in {'error', 'killed'}:
            from .idle_queue import settings
            from .recovery import recovery_plan

            recovery = recovery_plan(store, run, settings(), now=now)
            reason = recovery.get('exit_reason', 'operator intervention')
            phase = evidence.get('update_phase', 'launcher' if not run.get('pid') else 'execution')
            error = (detail if reason == 'watchdog_timeout' else evidence.get('error')) or detail
            stable = re.sub(r'0x[0-9a-fA-F]+|\b(?:19|20)\d{6}\b', '<value>', error)
            if reason != 'script_error' and not evidence.get('error'):
                stable = reason
            _fault(db, build, phase, [reason, stable], model, error, run['id'], now)
            result = recovery['recovery_status']
            db.execute("""INSERT INTO run_evidence VALUES (?,json_object('model_update_failure', ?))
                       ON CONFLICT(run_id) DO UPDATE SET data=json_set(data, '$.model_update_failure', ?)""",
                       (run['id'], f'{error} | {result}', f'{error} | {result}'))


def _seal(db, now, *, drained=False):
    while True:
        rows = db.execute("""SELECT build, MIN(finished) FROM model_update_outcomes
                            WHERE fit IS NOT NULL AND batch IS NULL
                            GROUP BY build ORDER BY MIN(finished), build LIMIT ?""", (BATCH_SIZE,)).fetchall()
        if not rows or (len(rows) < BATCH_SIZE and not drained and now - rows[0][1] < MAX_BATCH_AGE):
            return
        builds = json.dumps([row[0] for row in rows])
        members = db.execute("""SELECT run_id, model, build, fit, test FROM model_update_outcomes
                               WHERE fit IS NOT NULL AND batch IS NULL AND
                               build IN (SELECT value FROM json_each(?)) ORDER BY finished, run_id""", (builds,)).fetchall()
        identity = sha256(json.dumps([row[0] for row in members]).encode()).hexdigest()
        counts: dict[str, tuple[str, int, int]] = {}
        for _, model, build, fit, test in members:
            _, old_fit, old_test = counts.get(build, (model, 0, 0))
            counts[build] = model, old_fit + fit, old_test + test
        body = '\n'.join(f'{model}　fit {fit}　test {test}' for model, fit, test in counts.values())
        _notice(db, f'{MODEL_UPDATE}:batch:{identity}', 'model_update_success',
                'Non-production Model Update - success', body, 'success')
        db.execute("""UPDATE model_update_outcomes SET batch=? WHERE fit IS NOT NULL AND batch IS NULL
                      AND build IN (SELECT value FROM json_each(?))""", (identity, builds))


def has_success_tail(store: RunStore) -> bool:
    with _transaction(store) as db:
        return db.execute('SELECT 1 FROM model_update_outcomes WHERE fit IS NOT NULL AND batch IS NULL LIMIT 1').fetchone() is not None


def scan_finished(store: RunStore) -> None:
    with _transaction(store) as db:
        cursor = db.execute("""SELECT data FROM runs WHERE json_extract(data, '$.owner')='idle_worklist'
                            AND json_extract(data, '$.phase') IN
                            ('queued','starting','running','terminating','finalizing')""")
        if not any(is_model_update(json.loads(data)) for (data,) in cursor):
            _seal(db, time.time(), drained=True)


def deliver(sender, store: RunStore) -> bool:
    with _transaction(store) as db:
        _seal(db, time.time())
        rows = db.execute('SELECT id,body FROM model_update_outbox WHERE sent=0 ORDER BY rowid').fetchall()
    ok = True
    for identity, payload in rows:
        event = json.loads(payload)
        if event.get('kind') not in KINDS:
            continue
        try:
            sent = sender(event['title'], event['detail'], queue_on_failure=False, delivery_id=identity,
                          archive_only=event['kind'] == 'model_update_success' and event['status'] == 'success',
                          archive_metadata={'task': MODEL_UPDATE, 'mail_type': MODEL_UPDATE, 'status': event['status']})
        except (OSError, ValueError):
            sent = False
        if sent:
            with store.connect() as db:
                db.execute('UPDATE model_update_outbox SET sent=1 WHERE id=?', (identity,))
        else:
            ok = False
    return ok


def model_update_warnings(health: dict, *, host: str, timezone: str) -> bool:
    """Queue one operations digest per local calendar day while warnings are active."""
    from zoneinfo import ZoneInfo
    from src.proj.util.web.emailer import Email

    cycle, drift = health.get('cycle', []), health.get('drift', [])
    weekly_error = health.get('weekly_error')
    if not (cycle or drift or weekly_error):
        return False
    today = datetime.now(ZoneInfo(timezone)).date().isoformat()
    lines = [f'Host: {host}']
    if weekly_error:
        lines.append(f'Weekly model dependency verification failed and will retry: {weekly_error}')
    if cycle:
        lines.append('Automatic model updates are paused because of a dependency cycle.')
        lines.extend(f"{edge['upstream']} [{edge['source_build']}] → {edge['downstream']} "
                     f"[{edge['downstream_build']}] ({', '.join(edge['expressions'])})" for edge in cycle)
    for item in drift:
        nodes = ', '.join(change['node'] for change in item['changes'])
        lines.append(f"{item['model']} [{item['build']}]: hidden inputs changed for {nodes}. "
                     'The model can continue. Retrain and validate the affected nodes.')
    return Email.enqueue_once('Model update warnings', '\n'.join(lines),
                              delivery_id=f'model-update-health:{host}:{today}')
