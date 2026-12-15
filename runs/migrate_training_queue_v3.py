"""Fast-forward an explicitly drained v0.7.33 installation to the architecture contracts."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import file_digest
import json
from importlib import import_module
import os
from pathlib import Path
import re
import socket
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

import portalocker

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
training_blocker = _module('scheduling.git_update').training_blocker
queue_lock = _module('scheduling.idle_worklist').queue_lock
permit = _module('scheduling.maintenance_gate').permit
evidence = _module('scheduling.recovery').evidence
RunStore = _module('scheduling.runtime').RunStore
code_lease = _module('version_patch').code_lease
ledger_path = _module('version_patch').ledger_path

_BEFORE = dict(leases=1, ledger=1, queue=2, resume_ticket=2)
_AFTER = dict(leases=2, ledger=1, queue=3, resume_ticket=4)
_CONTRACTS = 'configs/automation/process_contracts.json'


def git(*args: str) -> str:
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def _pin(target: str) -> str:
    if not re.fullmatch('[0-9a-f]{40}', target) or git('rev-parse', '@{u}') != target:
        raise ValueError('Fetch and pin the reviewed upstream revision')
    before = git('rev-parse', 'HEAD')
    if git('status', '--porcelain'):
        raise ValueError('Dirty checkout')
    if (json.loads(git('show', target + ':' + _CONTRACTS)) != _AFTER
            or before != target and json.loads(git('show', before + ':' + _CONTRACTS)) != _BEFORE):
        raise ValueError('Unexpected process contracts')
    if git('merge-base', before, target) != before:
        raise ValueError('A fast-forward is required')
    return before


def _drained(directory: Path) -> None:
    if install_request.reconcile().get('phase') in install_request.ACTIVE:
        raise RuntimeError('Installation in progress or requires repair')
    if priority.enabled() and (reason := channels.checkout_blocker(Store(state_dir()), 'manual', unverified_only=True)):
        raise RuntimeError(reason)
    if reason := training_blocker():
        raise RuntimeError(reason)
    state = training_scheduler.status()
    if (state['mode'] != state['target'] or state['requests'] or state.get('promotion')
            or state.get('continuations') or state.get('queued_automatic')):
        raise RuntimeError('Training queue or continuations have not drained')
    # Disabled scheduling can hide queued runs and tickets from status().
    store = RunStore()
    attempts = store.owned('idle_worklist')
    if any(row['phase'] == 'queued' for row in attempts):
        raise RuntimeError('Queued research has not drained')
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
        raise RuntimeError(f'Resume ticket {identity} has no verified terminal outcome. '
                           'Keep the ticket and runs.sqlite for operator review before retrying migration.')


def _digest(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _snapshot(directory: Path, before: str, target: str) -> Path:
    """Keep the old contracts, durable receipts and consistent SQLite views for rollback."""
    folder = directory / 'contract-migrations'
    folder.mkdir(mode=0o700, exist_ok=True)
    final = folder / target
    if final.exists():
        receipt = json.loads((final / 'receipt.json').read_text())
        if (receipt['target'] != target or before not in (receipt['before'], target)
                or not receipt['files'] or any(_digest(final / name) != digest
                                               for name, digest in receipt['files'].items())):
            raise ValueError('Previous migration snapshot does not match')
        if before == target:
            return final
    elif before == target:
        raise ValueError('No verified pre-migration snapshot for this checkout')
    with TemporaryDirectory(dir=folder) as temp:
        root = Path(temp)
        (root / 'contracts.json').write_text(git('show', before + ':' + _CONTRACTS))
        for name in ('installed.json', 'training-scheduler.json'):
            path = directory / name
            if path.exists():
                (root / name).write_bytes(path.read_bytes())
        triggers = _trigger_receipt(directory, target)
        (root / 'pre-stop-systemd.json').write_bytes(triggers.read_bytes())
        tickets = root / 'maintenance-resumes'
        tickets.mkdir()
        for path in (directory / 'maintenance-resumes').glob('*.json'):
            (tickets / path.name).write_bytes(path.read_bytes())
        for path in (directory / 'runs.sqlite', ledger_path(directory.parent), state_dir() / 'ledger.sqlite'):
            if path.exists():
                name = path.parent.name + '-' + path.name
                with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as source, closing(
                        sqlite3.connect(root / name)) as dest:
                    source.backup(dest)
                    if dest.execute('PRAGMA quick_check').fetchone() != ('ok',):
                        raise ValueError('Invalid ledger snapshot')
        files = {str(p.relative_to(root)): _digest(p) for p in root.rglob('*') if p.is_file()}
        (root / 'receipt.json').write_text(json.dumps(dict(before=before, target=target, files=files)))
        if final.exists():
            final.rename(folder / f'{target}.previous-{uuid4().hex}')
        root.rename(final)
    return final


def _trigger_receipt(directory: Path, target: str) -> Path:
    return directory / 'contract-migrations' / f'{target}.systemd.json'


def _unit_state(name: str) -> dict[str, str]:
    raw = subprocess.check_output(
        ['systemctl', 'show', '--no-pager', '--property=LoadState,ActiveState,UnitFileState', '--', name],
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


def _prepare(directory: Path, before: str, target: str) -> None:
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
        states = {name: _unit_state(name) for name in files}
        with NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as temporary:
            json.dump(dict(before=before, target=target, units=files, states=states), temporary, indent=2)
            temporary.flush()
            os.fsync(temporary.fileno())
        Path(temporary.name).replace(path)
    timers = ' '.join(name for name in files if name.endswith('.timer'))
    logger.info('Saved pre-stop systemd state: %s', path)
    logger.info('After draining all work, disable and stop these timers: %s', timers)


def _check_stopped(directory: Path, before: str, target: str) -> None:
    path = _trigger_receipt(directory, target)
    receipt = json.loads(path.read_text())
    if receipt['target'] != target or before not in {receipt['before'], target}:
        raise RuntimeError(f'Systemd snapshot does not match this migration: {path}')
    files = _unit_files(directory)
    if files != receipt['units']:
        raise RuntimeError(f'Installed units changed since {path}. Check the installation request before proceeding.')
    for name in files:
        state = _unit_state(name)
        if name.endswith('.timer'):
            if (state.get('UnitFileState') not in {'disabled', 'masked', 'masked-runtime', 'static'}
                    or state['ActiveState'] != 'inactive'):
                raise RuntimeError(f'Old timer still enabled or active: {name}')
        elif state['ActiveState'] not in {'inactive', 'failed'}:
            raise RuntimeError(f'Wait for the old service to finish: {name}')


def main(target: str, *, prepare: bool = False) -> int:
    if sys.platform != 'linux' or os.getuid() == 0 or not (ROOT / 'pyproject.toml').is_file():
        raise ValueError('Run from the server checkout as the service user')
    if Path.cwd().resolve() != ROOT:
        raise ValueError('Run from the server checkout as the service user')
    directory = runtime_dir()
    with portalocker.Lock(str(directory / 'git-worker.lock'), timeout=0):
        before = _pin(target)
        if prepare:
            _prepare(directory, before, target)
            return 0
        if before == target:
            current = install_request.reconcile()
            verified = current.get('verification') or {}
            if (current.get('phase') == 'success' and verified.get('result') == 'verified'
                    and verified.get('approved_head') == target):
                logger.info('Target installation already verified: %s', current.get('id'))
                return 0
        with permit(exclusive=True, blocking=False, task_class='git'), code_lease(directory), queue_lock():
            _drained(directory)
            _check_stopped(directory, before, target)
            snapshot = _snapshot(directory, before, target)
            if _pin(target) != before:
                raise ValueError('Checkout moved during migration')
            if before != target:
                subprocess.run(['git', '-c', 'core.hooksPath=/dev/null', '-c', 'submodule.recurse=false',
                                '-c', 'merge.autostash=false', 'merge', '--ff-only', '--no-edit',
                                '--no-overwrite-ignore', target], cwd=ROOT, check=True)
            if git('rev-parse', 'HEAD') != target:
                raise RuntimeError('Unexpected checkout after fast-forward')
        logger.info('Target %s checked out. Recovery snapshot: %s', target, snapshot)
        result = subprocess.run([sys.executable, '-m', 'src.ops.scheduling.installer', 'defer',
                                 '--host', socket.gethostname().split('.')[0], '--approved-head', target],
                                cwd=ROOT)
        if result.returncode:
            logger.error('Installation registration exited %s. Check the original request with '
                         'bash runs/install_schedules.sh pending before retrying. Recovery snapshot: %s',
                         result.returncode, snapshot)
        return result.returncode


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target')
    parser.add_argument('--prepare', action='store_true', help='Save original units and timer state before stopping them')
    args = parser.parse_args()
    try:
        raise SystemExit(main(args.target, prepare=args.prepare))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, portalocker.LockException) as exc:
        logger.error('Upgrade stopped for target %s: %s', args.target, exc)
        raise SystemExit(1) from None
