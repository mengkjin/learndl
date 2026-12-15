"""Run opted-in state capture independently of the existing data backup queue."""
from __future__ import annotations

from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import time

from .remote import Baidu, RemoteError, atomic_json
from .state_bundle import BasePoint
from .state_crypto import MAX_SEALED_BYTES, verification_keys
from .state_publish import publish_state

__all__ = ['state_tick', 'publish_retained_state']

_INTERVAL = 24 * 60 * 60
_RETRY = 10 * 60


def _document(path: Path) -> dict:
    try:
        with path.open('rb') as stream:
            raw = stream.read(8193)
        if len(raw) <= 8192:
            value = json.loads(raw)
            if isinstance(value, dict):
                return value
    except FileNotFoundError:
        return {}
    raise ValueError('Invalid runtime state queue record')


def _capture(config: dict, state: Path, point: BasePoint) -> str:
    checkout = Path(config['checkout'])
    if not checkout.is_absolute() or not (checkout / 'pyproject.toml').is_file():
        raise ValueError('Runtime state exporter checkout is unavailable')
    command = [sys.executable, '-m', 'src.automation.launcher', 'backup-state',
               '--base-sequence', str(point.sequence), '--base-id', point.batch_id,
               '--base-sha256', point.manifest_sha256, '--recovery-public', str(state / 'state-recovery.pub'),
               '--signing-private', str(state / 'state-signing.key'), '--emit-id']
    result = subprocess.run(command, cwd=checkout, capture_output=True, timeout=40)
    if result.returncode:
        raise ValueError('Runtime state exporter failed')
    identity = result.stdout.decode('ascii').strip()
    if len(identity) != 64 or any(digit not in '0123456789abcdef' for digit in identity):
        raise ValueError('Runtime state exporter returned an invalid identity')
    return identity


def publish_retained_state(cloud: Baidu, state: Path, point: BasePoint, identity: str) -> dict:
    """Verify and send the same sealed candidate on every retry."""
    directory = state / 'sealed-runtime-state'
    if len(identity) != 64 or any(digit not in '0123456789abcdef' for digit in identity):
        raise ValueError('Invalid sealed bundle identity')
    path = directory / (identity + '.state')
    if path.is_symlink() or directory.is_symlink():
        raise ValueError('Sealed queue may not traverse symbolic links')
    with path.open('rb') as stream:
        blob = stream.read(MAX_SEALED_BYTES + 1)
    if sha256(blob).hexdigest() != identity:
        raise ValueError('Sealed bundle checksum mismatch')
    recipient, signer = verification_keys(state / 'state-recovery.pub', state / 'state-signing.pub')
    return publish_state(cloud, point, blob, recipient, signer, staging=state)


def state_tick(config: dict, cloud: Baidu, point: BasePoint | None) -> None:
    """Leave regular backups independent of state publication and retry failures."""
    state = Path(config['state'])
    if not (state / 'state-enabled').is_file():
        return
    # An independent narrow lock protects only the state package and retry records.
    with (state / 'runtime-state.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        now = time()
        error = state / 'runtime-state-error.json'
        status = state / 'runtime-state-status.json'
        queue = state / 'runtime-state-pending.json'
        try:
            if now < _document(error).get('retry_at', 0):
                return
            if pending := _document(queue):
                point = BasePoint(**pending['base'])
                identity = pending['sha256']
            else:
                if point is None:
                    return
                last = _document(status)
                if (last.get('base_sequence', 0) >= point.sequence and
                        now - last.get('published_at', 0) < _INTERVAL):
                    return
                if last.get('base_sequence', 0) > point.sequence:
                    return
                present = [state / name for name in ('state-recovery.pub', 'state-signing.pub', 'state-signing.key')]
                if not all(path.is_file() and not path.is_symlink() for path in present):
                    return
                _require_space(config, state, 3 * MAX_SEALED_BYTES)
                identity = _capture(config, state, point)
                atomic_json(queue, {'base': asdict(point), 'sha256': identity})
            sealed = state / 'sealed-runtime-state' / (identity + '.state')
            if sealed.is_file():
                _require_space(config, state, sealed.stat().st_size)
            receipt = publish_retained_state(cloud, state, point, identity)
            atomic_json(status, {'base_sequence': point.sequence, 'sha256': receipt['sha256'], 'published_at': time()})
            queue.unlink(missing_ok=True)
            sealed.unlink(missing_ok=True)
            error.unlink(missing_ok=True)
        except (OSError, ValueError, RemoteError, subprocess.SubprocessError) as exc:
            atomic_json(error, {'category': type(exc).__name__, 'retry_at': now + _RETRY})


def _require_space(config: dict, state: Path, needed: int) -> None:
    if shutil.disk_usage(state).free < config.get('reserve_bytes', 0) + needed:
        raise OSError('Backup state package would exceed the production disk reserve')
