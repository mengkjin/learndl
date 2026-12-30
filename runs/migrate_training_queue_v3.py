"""Fast-forward an explicitly drained v0.7.34 installation to the architecture contracts."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime
from hashlib import file_digest
import json
from importlib import import_module
import os
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time
from uuid import uuid4

import portalocker

from src.shared.file_ops import atomic_json, fsync_dir

# This file is extracted from the target Git tree and run outside the checkout.
# Use the current checkout's maintenance locks before switching. The installer
# always starts in a fresh interpreter from the target tree.
ROOT = Path.cwd().resolve()
_OPERATIONS = 'src.ops' if (ROOT / 'src/ops/scheduling/maintenance_gate.py').is_file() else 'src.automation'


def _module(suffix: str):
    return import_module(f'{_OPERATIONS}.{suffix}')


logger = _module('console').logger
channels = _module('scheduling.channels')
install_request = _module('scheduling.install_request')
priority = _module('scheduling.priority')
training_scheduler = _module('scheduling.training_scheduler')
Store = _module('scheduling.autofix_store').Store
state_dir = _module('scheduling.autofix_store').state_dir
runtime_dir = _module('scheduling.config').runtime_dir
_ACTIVITY = ('scheduling.maintenance_activity' if (ROOT / 'src/ops/scheduling/maintenance_activity.py').is_file()
             else 'scheduling.git_update')
training_blocker = _module(_ACTIVITY).training_blocker
_QUEUE = 'scheduling.idle_queue' if (ROOT / 'src/ops/scheduling/idle_queue.py').is_file() else 'scheduling.idle_worklist'
queue_lock = _module(_QUEUE).queue_lock
permit = _module('scheduling.maintenance_gate').permit
evidence = _module('scheduling.recovery').evidence
_RUN_STORE = 'scheduling.run_store' if (ROOT / 'src/ops/scheduling/run_store.py').is_file() else 'scheduling.runtime'
RunStore = _module(_RUN_STORE).RunStore
code_lease = _module('version_patch').code_lease
ledger_path = _module('version_patch').ledger_path

_BEFORE = dict(leases=1, ledger=1, queue=2, resume_ticket=2)
_AFTER = dict(leases=2, ledger=1, queue=3, resume_ticket=4)
_CONTRACTS = 'configs/automation/process_contracts.json'
_LOCAL_MAINTENANCE = {
    'alpha158_daily_v1': 'progress.sqlite',
    'citic_daily_launch_v1': 'progress.sqlite',
    'financial_filings_v1': 'progress.sqlite',  # Includes the mainbz and dividend audits.
    'financial_indicators_2025_v1': 'progress.sqlite',
    'financial_pit_302132_v1': 'progress.sqlite',
    'financial_pit_600816_v1': 'progress.sqlite',
    'financial_pit_920985_v1': 'progress.sqlite',
    'financial_replay_v1': 'progress.sqlite',
    'holding_disclosures_v1': 'progress.sqlite',
    'stock_factor_formulas_v1': 'progress-v2.sqlite',
}


def git(*args: str) -> str:
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def _pin(target: str) -> str:
    if not re.fullmatch('[0-9a-f]{40}', target):
        raise ValueError('Fetch and pin the reviewed upstream revision')
    before = git('rev-parse', 'HEAD')
    if before != target and git('rev-parse', '@{u}') != target:
        raise ValueError('Fetch and pin the reviewed upstream revision')
    if git('status', '--porcelain'):
        raise ValueError('Dirty checkout')
    if (json.loads(git('show', target + ':' + _CONTRACTS)) != _AFTER
            or before != target and json.loads(git('show', before + ':' + _CONTRACTS)) != _BEFORE):
        raise ValueError('Unexpected process contracts')
    if git('merge-base', before, target) != before:
        raise ValueError('A fast-forward is required')
    return before


def _legacy_schedule_exit(store, ticket: dict, run: dict) -> str | None:
    """Verify a consumed legacy schedule ticket without treating its failure as success."""
    # Both scheduler versions retry errored tickets only when the *ticket*
    # carries training_priority. The managed run itself can have a default priority.
    if (ticket.get('entry') != 'schedule' or ticket.get('ready') is not True
            or ticket.get('training_priority') is not None or not ticket.get('managed_parent')
            or run.get('phase') != 'error' or run.get('id') != ticket['id']
            or run.get('owner') != 'idle_worklist' or run.get('task_kind') != 'maintenance_resume'
            or run.get('suppress_auto_recovery') or run.get('installation_stop')
            or not run.get('started_at') or not run.get('finished_at')
            or run['finished_at'] < run['started_at']):
        return None
    parent = store.get(ticket['managed_parent'])
    if (parent.get('phase') != 'deferred' or parent.get('returncode') != 75
            or parent.get('suppress_auto_recovery') or 'term_at' in parent):
        return None
    pause = evidence(store, ticket['managed_parent'])
    if pause.get('script_outcome') != 'maintenance_paused' or pause.get('training_run_id') != ticket['id']:
        return None
    outcome = evidence(store, ticket['id'])
    recovery = outcome.get('recovery')
    if recovery is not None and (not isinstance(recovery, dict) or recovery.get('retry') is not False):
        return None
    if (run.get('returncode') == 1 and outcome.get('script_outcome') == 'error'
            and outcome.get('training_status') == 'failed'
            and (recovery is None or recovery.get('exit_reason') == 'script_error')):
        return 'script_error'
    if (run.get('returncode') in (-2, -15, 130, 143) and recovery
            and recovery.get('exit_reason') == 'interrupted'
            and outcome.get('script_outcome') in (None, 'interrupted')
            and outcome.get('training_status') in ('running', 'interrupted')):
        return 'interrupted'
    return None


def _drain_blockers(directory: Path) -> list[str]:
    blockers = []
    installation = install_request.reconcile()
    if installation.get('phase') in install_request.ACTIVE:
        blockers.append(f'Installation {installation.get("id")} is active or requires repair. Check pending.')
    transaction = directory / 'transaction.json'
    if transaction.exists() and json.loads(transaction.read_text()).get('phase') != 'complete':
        blockers.append('An installation transaction requires repair. Check the existing rollback receipt.')
    controls = Store(state_dir())
    if priority.enabled() and (reason := channels.checkout_blocker(controls, 'manual', unverified_only=True)):
        blockers.append(reason)
    for row in controls.rows():
        if row['phase'] in {'starting', 'running'}:
            blockers.append(f'Autofix operation {row["id"]} is still active or awaiting reconciliation.')
    if reason := training_blocker():
        blockers.append(reason)
    if reason := _module('scheduling.autofix').recorded_task_blocker():
        blockers.append(reason)
    state = training_scheduler.status()
    if state['mode'] != state['target']:
        blockers.append(f'Training mode transition has not drained ({state["mode"]} → {state["target"]}).')
    if state['requests']:
        blockers.append(f'Training requests have not drained: {", ".join(state["requests"])}')
    if promotion := state.get('promotion'):
        blockers.append(f'Training promotion {promotion["id"]} has not drained.')
    for key in ('continuations', 'queued_automatic'):
        if items := state.get(key):
            blockers.append(f'Training {key} have not drained: {", ".join(item["id"] for item in items)}')
    # Disabled scheduling can hide queued runs and tickets from status().
    store = RunStore()
    attempts = store.owned('idle_worklist')
    for row in attempts:
        if row['phase'] == 'queued':
            blockers.append(f'Queued research {row["id"]} has not drained.')
    # Match the deployed scheduler's latest retry for each ticket.
    tickets = {}
    for path in (directory / 'maintenance-resumes').glob('*.json'):
        ticket = json.loads(path.read_text())
        if ticket['id'] != path.stem:
            raise RuntimeError(f'Resume ticket identity mismatch: {path.name}')
        tickets[path.stem] = ticket
    latest = {row['resume_ticket_id']: row for row in attempts if row.get('resume_ticket_id')}
    final = {identity: (latest.get(identity) if ticket.get('training_priority') else None) or store.get(identity) for identity, ticket in tickets.items()}
    # A published successor is evidence that its parent handed off, provided
    # the exact managed attempt recorded a maintenance pause.
    settled = {key for key, row in final.items() if row.get('phase') in ('complete', 'cancelled')}
    by_run = {row['id']: key for key, row in final.items() if row.get('id')}
    successors: dict[str, set[str]] = {}
    for key, ticket in tickets.items():
        if ticket.get('ready') is True and (parent := by_run.get(ticket.get('managed_parent'))):
            successors.setdefault(parent, set()).add(key)
    for key, ticket in tickets.items():
        if key in successors or key in latest:
            continue
        if reason := _legacy_schedule_exit(store, ticket, final[key]):
            logger.info('Preserving failed legacy schedule resume %s (%s); no automatic ticket retry', key, reason)
            settled.add(key)
    for key in list(settled):
        # Walk the parent chain once per terminal branch. An ambiguous fork is
        # an operator error and cannot establish that all work was settled.
        while (parent := by_run.get(tickets[key].get('managed_parent'))) and parent not in settled:
            row = final[parent]
            if (successors.get(parent) != {key} or row.get('phase') != 'deferred'
                    or row.get('returncode') != 75 or row.get('suppress_auto_recovery')
                    or evidence(store, row['id']).get('script_outcome') != 'maintenance_paused'):
                break
            settled.add(parent)
            key = parent
    for identity, ticket in tickets.items():
        if identity in settled:
            continue
        # Neither old nor new workers can consume an unpublished ordinary
        # ticket without a managed priority parent. Retain the file as evidence.
        if (ticket.get('ready') is False and not final[identity] and identity not in successors
                and not (ticket.get('training_priority') and ticket.get('managed_parent'))):
            logger.info('Preserving unpublished, inactive resume ticket %s in the migration snapshot', identity)
            continue
        blockers.append(f'Resume ticket {identity} has no verified terminal outcome. '
                        'Keep the ticket and runs.sqlite for operator review before retrying migration.')
    return blockers


def _pause_deadline(scope: str) -> float:
    return _module('scheduling.pause_state').read_pauses(state_dir()).get(scope, {}).get('expires_at', 0)


def _hold_cutover(target: str) -> None:
    control = state_dir()
    with portalocker.Lock(str(control / 'admission.lock'), mode='r+', timeout=10):
        # The extracted script also runs on old code that has no cutover hold API.
        marker = control / 'contract-cutover.json'
        if marker.exists() and json.loads(marker.read_text()).get('target') != target:
            raise RuntimeError(f'Another contract migration hold is active: {marker}')
        atomic_json(marker, dict(target=target, scopes=['business', 'system']))


def _preflight(directory: Path, *, switched: bool, required_files: set[str] | None = None) -> dict[str, Path]:
    blockers = _drain_blockers(directory)
    for scope in ('business', 'system'):
        expires = _pause_deadline(scope)
        if expires > time():
            logger.info('%s paused until %s (%.1f minutes remaining)', scope,
                        datetime.fromtimestamp(expires).astimezone().isoformat(), (expires - time()) / 60)
        elif scope == 'business' and not switched:
            blockers.append('Pause business tasks and let continuous maintenance exit at a checkpoint.')
        elif scope == 'system' and not switched:
            logger.warning('System updates are open. Check Git, patch and Autofix activity.')
    if not switched:
        try:
            version = _module('version_patch').status(ROOT, directory.parent)
            if not version['ready']:
                pending = ', '.join(patch.id for patch in version['pending'])
                blockers.append(f'Old version patches are incomplete ({version["applied"]} → {version["target"]}; '
                                f'pending: {pending or "none"}). Check version_patch status on the old checkout.')
            if _module('patch_services').PatchServices(ROOT, directory.parent).journal.exists():
                blockers.append('Old patch interface recovery is outstanding. Check version_patch status.')
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
            blockers.append(f'Cannot verify old patch ledger: {exc}')
    if queued := Store(state_dir()).scheduled():
        logger.info('Existing calendar requests kept by the scheduler: %s', ', '.join(key for key, _ in queued))
    sources = {}
    try:
        sources = _backup_sources(directory)
        if missing := (required_files or set()) - sources.keys():
            blockers.append(f'Previously observed state files are missing: {", ".join(sorted(missing))}')
        if not switched:
            _check_backup_space(directory, sources)
    except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:
        blockers.append(f'Cannot prepare migration backup: {exc}')
    if blockers:
        raise RuntimeError('Migration preflight blocked:\n- ' + '\n- '.join(blockers))
    return sources


def _digest(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _read_db(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)


def _backup_sources(directory: Path) -> dict[str, Path]:
    from src.proj import PATH

    paths = {name: directory / name for name in ('installed.json', 'training-scheduler.json')}
    paths['configs/automation/nightly.yaml'] = ROOT / 'configs/automation/nightly.yaml'
    paths['scheduling-runs.sqlite'] = directory / 'runs.sqlite'
    for path in (ledger_path(directory.parent), state_dir() / 'ledger.sqlite'):
        paths[f'{path.parent.name}-{path.name}'] = path
    for name in ('work.sqlite', 'continuous_maintenance.json', 'nightly_maintenance.json', 'quarantine.json'):
        paths[f'data-maintenance/{name}'] = directory / 'data-maintenance' / name
    for folder, filename in _LOCAL_MAINTENANCE.items():
        key = f'{folder}/{filename}'
        paths[f'machine/{key}'] = PATH.lc_machine / key
    for key in ('Rcquant/.sec_none_migration/progress.sqlite', 'Rcquant/.alt_minute_backfill/cutoffs.json'):
        paths[f'miscellaneous/{key}'] = PATH.miscel / key
    for file in (directory / 'maintenance-resumes').glob('*.json'):
        paths[f'maintenance-resumes/{file.name}'] = file
    model_state = PATH.lc_machine / 'model_archive_reconcile_v1'
    for file in (*model_state.glob('*.json'), *(model_state / 'receipts').glob('*.json')):
        paths[f'machine/{file.relative_to(PATH.lc_machine)}'] = file
    result = {}
    for name, path in paths.items():
        try:
            path.stat()
        except FileNotFoundError:
            if path.is_symlink():
                raise ValueError(f'Broken state link: {path}') from None
            continue
        if not path.is_file():
            raise ValueError(f'Expected a state file: {path}')
        result[name] = path
    if 'data-maintenance/continuous_maintenance.json' in result and 'data-maintenance/work.sqlite' not in result:
        raise ValueError('Continuous maintenance has a status record but no work.sqlite')
    return result


def _check_backup_space(directory: Path, sources: dict[str, Path]) -> None:
    required = 1 << 20
    for name, path in sources.items():
        if name.endswith('.sqlite'):
            with closing(_read_db(path)) as db:
                if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
                    raise ValueError(f'Invalid migration ledger: {path}')
                required += db.execute('PRAGMA page_count').fetchone()[0] * db.execute('PRAGMA page_size').fetchone()[0]
        else:
            with path.open('rb') as stream:
                required += os.fstat(stream.fileno()).st_size
    if shutil.disk_usage(directory).free < required:
        raise RuntimeError(f'Insufficient free space for migration backup ({required} bytes needed)')


def _verified_snapshot(final: Path, before: str, target: str) -> dict:
    receipt = json.loads((final / 'receipt.json').read_text())
    if (receipt['target'] != target or before not in (receipt['before'], target)
            or not {'contracts.json', 'pre-stop-systemd.json'} <= receipt['files'].keys()):
        raise ValueError('Previous migration snapshot does not match')
    for name, entry in receipt['files'].items():
        path = final / name
        if (not path.resolve().is_relative_to(final.resolve()) or not path.is_file()
                or path.stat().st_size != entry['size'] or _digest(path) != entry['sha256']):
            raise ValueError(f'Previous migration snapshot does not match: {name}')
    return receipt


def _snapshot(directory: Path, before: str, target: str, sources: dict[str, Path]) -> Path:
    """Keep the old contracts, durable receipts and consistent SQLite views for rollback."""
    folder = directory / 'contract-migrations'
    folder.mkdir(mode=0o700, exist_ok=True)
    final = folder / target
    if final.exists():
        _verified_snapshot(final, before, target)
        if before == target:
            return final
    elif before == target:
        raise ValueError('No verified pre-migration snapshot for this checkout')
    with TemporaryDirectory(dir=folder) as temp:
        root = Path(temp)
        (root / 'contracts.json').write_text(git('show', before + ':' + _CONTRACTS))
        triggers = _trigger_receipt(directory, target)
        (root / 'pre-stop-systemd.json').write_bytes(triggers.read_bytes())
        for name, source in sources.items():
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith('.sqlite'):
                with closing(_read_db(source)) as db, closing(sqlite3.connect(destination)) as backup:
                    db.backup(backup)
                    if backup.execute('PRAGMA quick_check').fetchone() != ('ok',):
                        raise ValueError(f'Invalid ledger snapshot: {source}')
            else:
                shutil.copyfile(source, destination)
        files = {str(path.relative_to(root)): dict(sha256=_digest(path), size=path.stat().st_size)
                 for path in root.rglob('*') if path.is_file()}
        for name in files:
            with (root / name).open('rb') as stream:
                os.fsync(stream.fileno())
        for path in root.rglob('*'):
            if path.is_dir():
                fsync_dir(path)
        atomic_json(root / 'receipt.json', dict(before=before, target=target, files=files))
        if final.exists():
            final.rename(folder / f'{target}.previous-{uuid4().hex}')
        root.rename(final)
        fsync_dir(folder)
    return final


def _trigger_receipt(directory: Path, target: str) -> Path:
    return directory / 'contract-migrations' / f'{target}.systemd.json'


def _unit_state(name: str) -> dict[str, str]:
    raw = subprocess.check_output(
        ['systemctl', 'show', '--no-pager',
         '--property=LoadState,ActiveState,UnitFileState,NextElapseUSecRealtime', '--', name],
        text=True, timeout=10,
    )
    state = dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)
    if state.get('LoadState') not in {'loaded', 'masked'} or not state.get('ActiveState'):
        raise RuntimeError(f'Unable to verify systemd unit {name}')
    return state


def _unit_files(directory: Path) -> dict[str, str]:
    # Include installed system units even when an old manifest is incomplete.
    installer = _module('scheduling.installer')
    pattern = _module('scheduling.install_privileged').NAME
    manifest = directory / 'manifest.json'
    names = set(json.loads(manifest.read_text())['units']) if manifest.exists() else set()
    names.update(path.name for path in installer.UNIT_DIR.glob('learndl-*') if pattern.fullmatch(path.name))
    if not names or any(not pattern.fullmatch(name) for name in names):
        raise RuntimeError('Unable to identify the installed Learndl units')
    return {name: (installer.UNIT_DIR / name).read_text() for name in sorted(names)}


def _prepare(directory: Path, before: str, target: str, sources: dict[str, Path]) -> None:
    if before == target:
        raise RuntimeError('Use the pre-switch systemd receipt from the original checkout')
    path = _trigger_receipt(directory, target)
    path.parent.mkdir(mode=0o700, exist_ok=True)
    files = _unit_files(directory)
    if path.exists():
        original = json.loads(path.read_text())
        if original['before'] != before or original['units'] != files:
            raise RuntimeError(f'Original unit definitions differ from {path}')
    else:
        observed = time()
        states = {name: _unit_state(name) for name in files}
        if not any(row['ActiveState'] == 'active' for name, row in states.items() if name.endswith('.timer')):
            raise RuntimeError('Record original systemd state with the old timers still active.')
        config = _module('scheduling.config').require_installed_config()
        if config.get('scheduler_version', 1) < 3:
            raise RuntimeError('Expected installed calendar scheduler version 3')
        atomic_json(path, dict(
            before=before, target=target, units=files, states=states, calendar=config,
            observed_at=observed, maintenance=sorted(sources.keys()),
        ))
    timers = ' '.join(name for name in files if name.endswith('.timer'))
    logger.info('Saved pre-stop systemd state: %s', path)
    receipt = json.loads(path.read_text())
    for name, row in receipt['states'].items():
        if name.startswith('learndl-schedule-') and row.get('NextElapseUSecRealtime'):
            logger.info('%s next trigger at capture: %s', name, row['NextElapseUSecRealtime'])
    logger.info('After draining all work, disable and stop these timers: %s', timers)


def _check_stopped(directory: Path, before: str, target: str) -> None:
    path = _trigger_receipt(directory, target)
    receipt = json.loads(path.read_text())
    if receipt['target'] != target or before not in {receipt['before'], target}:
        raise RuntimeError(f'Systemd snapshot does not match this migration: {path}')
    files = _unit_files(directory)
    if files != receipt['units']:
        raise RuntimeError(f'Installed units changed since {path}. Check the installation request before proceeding.')
    if _module('scheduling.config').require_installed_config() != receipt['calendar']:
        raise RuntimeError(f'Installed calendar configuration changed since {path}. Review the original receipt.')
    for name in files:
        state = _unit_state(name)
        if name.endswith('.timer'):
            if (state.get('UnitFileState') not in {'disabled', 'masked', 'masked-runtime', 'static'}
                    or state['ActiveState'] != 'inactive'):
                raise RuntimeError(f'Old timer still enabled or active: {name}')
        elif state['ActiveState'] not in {'inactive', 'failed'}:
            raise RuntimeError(f'Wait for the old service to finish: {name}')


def _lost_progress(saved: Path, current: Path, statements: tuple[str, ...]) -> list[str]:
    with closing(_read_db(saved)) as db:
        db.execute('ATTACH DATABASE ? AS live', (current.resolve().as_uri() + '?mode=ro',))
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        live_tables = {row[0] for row in db.execute("SELECT name FROM live.sqlite_master WHERE type='table'")}
        differences = []
        for statement in statements:
            table = statement.split(' FROM ')[1].split()[0]
            if table not in tables:
                continue
            if table not in live_tables:
                differences.append(f'missing table {table}')
                continue
            after = statement.replace(f' FROM {table}', f' FROM live.{table}')
            if count := db.execute(f'SELECT count(*) FROM ({statement} EXCEPT {after})').fetchone()[0]:
                differences.append(f'{table}: {count} saved rows no longer match')
        return differences


def _maintenance_differences(snapshot: Path, files: dict, sources: dict[str, Path]) -> list[str]:
    differences = []
    for name in files:
        if not name.startswith(('data-maintenance/', 'machine/', 'miscellaneous/')):
            continue
        current = sources.get(name)
        if current is None:
            differences.append(f'{name}: missing')
            continue
        if name == 'data-maintenance/work.sqlite':
            checks = (
                "SELECT job FROM work WHERE channel='continuous_maintenance' AND status='complete'",
                "SELECT key FROM continuous_stages",
                "SELECT key FROM continuous_stages WHERE state='complete'",
                "SELECT json_remove(value, '$.head') FROM continuous_manifest",
            )
        elif name.endswith('.sqlite'):
            checks = (
                'SELECT stage, item FROM checkpoints',
                "SELECT stage, item, value FROM checkpoints WHERE stage IN ('scope', 'plan')"
                " OR stage LIKE '%/scope' OR stage LIKE '%/plan' OR item IN ('plan', 'bounds', 'manifest')",
            )
        else:
            if (name.endswith('/scope.json') or '/receipts/' in name) and _digest(current) != files[name]['sha256']:
                differences.append(f'{name}: frozen state changed')
            continue
        differences.extend(f'{name}: {detail}' for detail in _lost_progress(snapshot / name, current, checks))
    return differences


def _verify(directory: Path, target: str) -> int:
    if (not re.fullmatch('[0-9a-f]{40}', target) or git('rev-parse', 'HEAD') != target
            or _OPERATIONS != 'src.ops'):
        raise ValueError('Verification requires the migrated checkout and its full target SHA')
    snapshot = directory / 'contract-migrations' / target
    receipt = _verified_snapshot(snapshot, target, target)
    from src.ops.scheduling.cutover_calendar import reconciliation

    verified = []
    for path in install_request.directory().glob('*.json'):
        if path.name == 'current.json':
            continue
        request = json.loads(path.read_text())
        result = request.get('verification') or {}
        if install_request.verified_cutover(request, target, directory):
            verified.append((result['calendar_verified_at'], request['id']))
    if not verified:
        raise RuntimeError('No verified contract migration installation. Check Watchdog pending.')
    ended, identity = min(verified)
    sources = _backup_sources(directory)
    differences = _maintenance_differences(snapshot, receipt['files'], sources)
    old = json.loads((snapshot / 'pre-stop-systemd.json').read_text())
    report = reconciliation(old, ended, state_dir() / 'ledger.sqlite',
                            _module('scheduling.config').require_installed_config(), snapshot, time())
    logger.info('%s', json.dumps(dict(target=target, installation=identity, snapshot=str(snapshot),
                                     maintenance_differences=differences, calendar=report), indent=2))
    return int(bool(differences))


def main(target: str, *, prepare: bool = False, verify: bool = False) -> int:
    if sys.platform != 'linux' or os.getuid() == 0 or not (ROOT / 'pyproject.toml').is_file():
        raise ValueError('Run from the server checkout as the service user')
    if Path.cwd().resolve() != ROOT:
        raise ValueError('Run from the server checkout as the service user')
    directory = runtime_dir()
    if verify:
        return _verify(directory, target)
    with portalocker.Lock(str(directory / 'git-worker.lock'), timeout=0):
        before = _pin(target)
        if prepare:
            if before == target:
                raise RuntimeError('Use the pre-switch systemd receipt from the original checkout')
            sources = _preflight(directory, switched=False)
            _prepare(directory, before, target, sources)
            return 0
        if before == target:
            current = install_request.reconcile()
            if install_request.verified_cutover(current, target, directory):
                logger.info('Target installation already verified: %s', current.get('id'))
                return 0
            held_target, scopes = _module('scheduling.pause_state').contract_cutover(state_dir())
            if held_target != target or scopes != {'business', 'system'}:
                raise RuntimeError('No matching contract migration hold. Check the original installation receipt.')
        with permit(exclusive=True, blocking=False, task_class='git'), code_lease(directory), queue_lock():
            _check_stopped(directory, before, target)
            receipt = json.loads(_trigger_receipt(directory, target).read_text())
            sources = _preflight(directory, switched=before == target, required_files=set(receipt['maintenance']))
            snapshot = _snapshot(directory, before, target, sources)
            if before != target and _pause_deadline('business') <= time():
                raise RuntimeError('Business pause expired while preparing the snapshot. Renew it before retrying.')
            if _pin(target) != before:
                raise ValueError('Checkout moved during migration')
            _hold_cutover(target)
            if before != target:
                subprocess.run(['git', '-c', 'core.hooksPath=/dev/null', '-c', 'submodule.recurse=false',
                                '-c', 'merge.autostash=false', 'merge', '--ff-only', '--no-edit',
                                '--no-overwrite-ignore', target], cwd=ROOT, check=True)
            if git('rev-parse', 'HEAD') != target:
                raise RuntimeError('Unexpected checkout after fast-forward')
        logger.info('Target %s checked out. Recovery snapshot: %s', target, snapshot)
        result = subprocess.run([sys.executable, '-m', 'src.ops.scheduling.installer', 'defer',
                                 '--host', socket.gethostname().split('.')[0], '--approved-head', target,
                                 '--contract-migration'],
                                cwd=ROOT)
        if result.returncode:
            logger.error('Installation registration exited %s. Check the original request with '
                         'bash runs/install_schedules.sh pending before retrying. Recovery snapshot: %s',
                         result.returncode, snapshot)
        return result.returncode


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--prepare', action='store_true', help='Check readiness and save original systemd state')
    actions.add_argument('--verify', action='store_true', help='Report maintenance continuity and calendar reconciliation')
    args = parser.parse_args()
    try:
        raise SystemExit(main(args.target, prepare=args.prepare, verify=args.verify))
    except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyError, TypeError,
            subprocess.SubprocessError, portalocker.LockException) as exc:
        logger.error('Upgrade stopped for target %s: %s', args.target, exc)
        raise SystemExit(1) from None
