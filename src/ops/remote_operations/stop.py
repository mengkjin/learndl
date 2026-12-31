"""Prepare an online stop and accept confirmation only in a privileged human terminal."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from time import time
from typing import Literal

import psutil

import portalocker

from src.shared.artifact_config import Config
from src.shared.artifact_sandbox import sandboxed
from src.ops.console import logger
from src.ops.scheduling.operator_stop import prepare, stop, store_for
from src.ops.scheduling.research_pause import installed_compatible, is_research_run
from src.ops.scheduling.process_scope import boot_id
from src.shared.file_ops import atomic_json, real_tree

from .protocol import Pairing, ProtocolError, Request, canonical, identifier, read_message, request_digest

__all__ = ['handle', 'confirm_interactive']

_TTL = 120
_KINDS = {'factor_sequence', 'rl_experiment', 'non_production_model_update', 'maintenance_resume'}
_Action = tuple[Literal['succeeded', 'unavailable', 'rejected'], dict[str, object]]


def _path(config: Config, identity: object) -> Path:
    return real_tree(config.state / 'remote_operations' / 'stop_previews' / (identifier(identity) + '.json'))


def _run_id(run: dict) -> str:
    identity = identifier(run.get('id'))
    declared = run.get('task_kind')
    if (not is_research_run(run) or (declared not in _KINDS and not
            (declared is None and run.get('schedule_reference') and run.get('revisions')))
            or run.get('phase') != 'running' or run.get('operator_stop')
            or not run.get('boot_id') or run['boot_id'] != boot_id()):
        raise ProtocolError('Only a verified running research task can be selected')
    return identity


def _snapshot(identity: str) -> tuple[dict, str]:
    store = store_for('scheduler')
    run = store.get(identity)
    if _run_id(run) != identity or not store.links(identity):
        raise ProtocolError('A supervised task link is required')
    try:
        binding = prepare(f'managed:scheduler:{identity}', run.get('pid'), run.get('process_created'))
    except RuntimeError as exc:
        raise ProtocolError('Target process identity changed') from exc
    pid = binding.get('pid')
    if type(pid) is not int or pid < 1:
        raise ProtocolError('A verified process ID is required')
    group = os.getpgid(pid)
    label = run.get('task')
    if not isinstance(label, str) or not re.fullmatch(r'[A-Za-z0-9_.@:-]{1,96}', label):
        label = 'research'
    return {**binding, 'process_group': group}, label


def _preview(config: Config, peer: Pairing, request: Request, now: float) -> _Action:
    identity = identifier(request['parameters']['run_id'])
    binding, label = _snapshot(identity)
    path = _path(config, request['id'])
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    deadline = min(request['expires_at'], now + _TTL)
    frozen = {'preview_id': request['id'], 'host': peer.server, 'actor': peer.actor,
              'generation': peer.generation, 'run_id': identity, 'binding': binding,
              'action': 'stop-managed-research', 'digest': request_digest(request), 'label': label,
              'expires_at': deadline}
    if path.is_file():
        previous = read_message(path)
        if any(previous.get(key) != value for key, value in frozen.items() if key != 'expires_at'):
            raise ProtocolError('Stop preview already belongs to another identity')
        frozen = previous
    else:
        atomic_json(path, frozen)
        path.chmod(0o600)
    return 'succeeded', {'code': 'stop_preview', 'preview_id': request['id'], 'run_id': identity,
                         'label': label, 'expires_at': frozen['expires_at'], 'confirmation': 'server-terminal',
                         'generation': peer.generation, 'recovery_effect': 'suppress_automatic_recovery'}


def _status(peer: Pairing, request: Request, database: sqlite3.Connection) -> _Action:
    preview = request['parameters']['preview_id']
    row = database.execute('SELECT receipt FROM remote_receipt WHERE actor=? AND request_id=?',
                           (peer.actor, preview)).fetchone()
    prior = json.loads(row[0])['result'] if row else {}
    if prior.get('code') != 'stop_preview' or prior.get('generation') != peer.generation:
        return 'unavailable', {'code': 'stop_preview_not_found'}
    run = store_for('scheduler').get(prior['run_id'])
    confirmed = run.get('operator_confirmation') == preview
    exited = bool(confirmed and run.get('exited_at'))
    settled = bool(confirmed and (run.get('finished_at') or run.get('phase') in ('killed', 'cancelled', 'complete', 'error')))
    phase = ('settled' if settled else 'exited' if exited else 'stop_requested') if confirmed else (
             'expired' if time() >= prior['expires_at'] else 'awaiting_human')
    return 'succeeded', {'code': 'stop_status', 'preview_id': preview, 'run_id': prior['run_id'],
                         'phase': phase, 'stop_requested': confirmed, 'exited': exited, 'settled': settled,
                         'artifact_acceptance': 'unverified'}


def handle(config: Config, peer: Pairing, request: Request, now: float, database: sqlite3.Connection) -> _Action:
    try:
        if request['operation'] == 'stop.preview':
            return _preview(config, peer, request, now)
        if request['operation'] == 'stop.status':
            return _status(peer, request, database)
        raise ProtocolError('Unknown stop operation')
    except (ValueError, ProcessLookupError, psutil.Error):
        return 'rejected', {'code': 'stop_identity_not_eligible'}


def _verify_preview(config: Config, frozen: dict[str, object], preview_id: str) -> tuple[str, dict]:
    if (frozen.get('preview_id') != preview_id or frozen.get('host') != config.source_host
            or frozen.get('action') != 'stop-managed-research'):
        raise ProtocolError('Stop preview does not belong to this publisher')
    expires = frozen.get('expires_at')
    if not isinstance(expires, (int, float)) or expires <= time():
        raise ProtocolError('Stop preview expired')
    actor = frozen.get('actor')
    if not isinstance(actor, str):
        raise ProtocolError('Approving identity is missing')
    peer = Pairing.load(config, actor=actor)
    if peer.generation != frozen.get('generation'):
        raise ProtocolError('Stop preview belongs to a retired pairing')
    run_id = identifier(frozen.get('run_id'))
    binding, _ = _snapshot(run_id)
    if canonical(frozen.get('binding')) != canonical(binding):
        raise ProtocolError('Target process or process group changed')
    return run_id, binding


def _reauthenticate() -> None:
    """Require a fresh administrator credential and reject passwordless validation."""
    sudo = shutil.which('sudo', path=os.defpath)
    if sudo is None:
        raise ProtocolError('The server has no interactive administrator verifier')
    environment = dict(os.environ)
    environment.pop('SUDO_ASKPASS', None)
    probe = subprocess.run([sudo, '-k', '-n', '-v'], capture_output=True, env=environment, check=False, timeout=5)
    if probe.returncode == 0:
        raise ProtocolError('Server administrator validation permits passwordless approval')
    if subprocess.run([sudo, '-k', '-v'], env=environment, check=False, timeout=100).returncode:
        raise ProtocolError('Administrator verification failed')


def confirm_interactive(config: Config, preview_id: str) -> dict[str, object]:
    """Recheck the frozen target on the server after independent administrator authentication."""
    if (not config.enabled or config.role != 'publisher' or sandboxed() or not installed_compatible()
            or not sys.stdin.isatty() or not sys.stdout.isatty()
            or os.tcgetpgrp(sys.stdin.fileno()) != os.getpgrp()):
        raise ProtocolError('Stop confirmation requires a foreground server terminal')
    path = _path(config, preview_id)
    frozen = read_message(path)
    run_id, _ = _verify_preview(config, frozen, preview_id)
    phrase = f'STOP {run_id[-8:]}'
    logger.info('Stop %s (%s) and disable automatic recovery. Unfinished progress may be lost.',
                frozen.get('label'), run_id)
    try:
        if input(f'Type {phrase} to confirm: ').strip() != phrase:
            raise ProtocolError('Stop was not confirmed')
        _reauthenticate()
    except (EOFError, subprocess.TimeoutExpired):
        raise ProtocolError('Stop confirmation was interrupted or expired') from None
    with portalocker.Lock(str(path.with_suffix('.lock')), timeout=0):
        frozen = read_message(path)
        run_id, binding = _verify_preview(config, frozen, preview_id)
        group = binding.pop('process_group')
        stop(f'managed:scheduler:{run_id}', binding, origin='Remote operator confirmation',
             confirmation=preview_id, process_group=group)
    return {'code': 'stop_requested', 'run_id': run_id, 'preview_id': preview_id}
