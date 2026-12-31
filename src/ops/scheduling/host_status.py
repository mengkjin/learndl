"""Collect and publish a bounded, read-only summary of a managed server."""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from stat import S_ISREG
import json
import re
import time
from typing import TypedDict

from src.shared.artifact_config import Config
from src.ops.artifact_exchange.share import RUNTIME_STATE
from src.ops.console import logger
from src.ops.remote_operations.protocol import publisher_pairings
from src.shared.file_ops import atomic_json, real_tree
from src.shared.resource.host import sample_resources

from .autofix_store import state_dir
from .rollback_control import active as rollback_active, request as rollback_request

__all__ = ['FILENAME', 'HostStatus', 'host_directory', 'decode_status', 'publish_host_status', 'read_host_status']

FILENAME = 'host-status.json'
_SAMPLE_INTERVAL = 30
_MAX_SNAPSHOT = 8192
_TOKEN = re.compile(r'[a-zA-Z0-9_.:-]{1,96}')
_SHA = re.compile(r'[0-9a-f]{40,64}')
_WAIT_REASONS = {'disabled', 'busy', 'gpu_memory', 'backoff', 'maintenance', 'paused',
                 'data_rollback', 'mode_transition', 'no_eligible_schedules', 'unknown'}
_BACKUP_PHASES = {'initial', 'scan', 'upload', 'pack', 'commit', 'catchup', 'idle',
                  'awaiting_activation', 'awaiting_first_tick', 'unknown'}
_SERVICE_NAMES = ('daily_update', 'weekly_update', 'production_model_update',
                  'nightly_maintenance', 'continuous_maintenance', 'announcement_update', 'storage_insights')
_SERVICE_STATES = {'idle', 'disabled', 'waiting', 'running'}
_INSTALL_PHASES = {'current', 'authorization_required', 'blocked', 'registering', 'waiting',
                   'installing', 'failed', 'cancelled', 'success'}
_INSTALL_REASONS = {'busy', 'draining', 'expired', 'repair_required', 'patch', 'transaction',
                    'check_failed', 'conflicts', 'unverified'}
_INSTALL_NAME = re.compile(
    r'(?:manifest: )?(?:learndl-[a-z0-9_-]{1,64}\.(?:service|timer)(?: state)?|desktop-autostart)'
    r'|installed\.json|install_protocol|configuration-conflicts|worker_bootstrap\.py|policy\.py'
    r'|worker-settings\.json|worker\.pyz|worker\.json'
)


class HostStatus(TypedDict):
    schema: int
    source_host: str
    sampled_at: float
    generation: float
    capabilities: list[str]
    installation: dict[str, object]
    git: dict[str, object]
    queue: dict[str, object]
    services: dict[str, dict[str, object]]
    rollback: dict[str, object]
    backup: dict[str, object]
    resources: dict[str, object]


def host_directory(shared: Path, host: str) -> Path:
    return RUNTIME_STATE.root(shared) / sha256(host.encode()).hexdigest()


def _read(path: Path, *, limit: int = 1024 * 1024) -> Mapping[str, object]:
    try:
        if not S_ISREG(path.stat(follow_symlinks=False).st_mode):
            return {}
        with path.open('rb') as stream:
            raw = stream.read(limit + 1)
        if len(raw) <= limit:
            return _mapping(json.loads(raw))
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, dict) else {}


def _number(value: object, *, maximum: float = 1e15) -> float | None:
    if isinstance(value, (float, int)) and not isinstance(value, bool) and 0 <= value <= maximum:
        return float(value)
    return None


def _integer(value: object) -> int | None:
    return value if type(value) is int and 0 <= value <= 10**12 else None


def _token(value: object) -> str | None:
    return value if isinstance(value, str) and _TOKEN.fullmatch(value) else None


def _revision(value: object) -> str | None:
    return value if isinstance(value, str) and _SHA.fullmatch(value) else None


def _enum(value: object, choices: set[str]) -> str:
    return value if isinstance(value, str) and value in choices else 'unknown'


def _installation_fields(data: Mapping[str, object]) -> dict[str, object]:
    fields: dict[str, object] = {'state': _enum(data.get('state'), {'current', 'drift', 'pending'}),
                                 'checked_at': _number(data.get('checked_at'))}
    if 'phase' not in data:
        return fields
    changes = data.get('changes')
    digest = data.get('digest')
    fields.update(phase=_enum(data.get('phase'), _INSTALL_PHASES),
                  reason=_enum(data.get('reason'), _INSTALL_REASONS),
                  revision=_revision(data.get('revision')),
                  digest=digest if isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest) else None,
                  expires_at=_number(data.get('expires_at')), updated_at=_number(data.get('updated_at')),
                  change_count=_integer(data.get('change_count')),
                  changes=[name for name in changes[:10] if isinstance(name, str) and _INSTALL_NAME.fullmatch(name)]
                  if isinstance(changes, list) else [])
    return fields


def _installation(root: Path, runtime: Path, now: float) -> dict[str, object]:
    """Combine the last periodic check with the read-only installer receipt. Never reconcile here."""
    check = _read(runtime / 'scheduling' / 'installation-check.json')
    path = state_dir(root).parent / 'installation' / 'current.json'
    request = _read(path, limit=8 * 1024 * 1024)
    checked = _number(check.get('checked_at'))
    updated = _number(request.get('updated_at'))
    expires = _number(request.get('expires_at'))
    event = check.get('event')
    phase = request.get('phase')
    verification = _mapping(request.get('verification'))
    changes = check.get('changes')
    names = [Path(key).name for key in changes if isinstance(key, str)] if isinstance(changes, list) else []
    fields: dict[str, object] = {'checked_at': checked, 'revision': check.get('revision'),
                                 'change_count': len(names), 'changes': names,
                                 'digest': check.get('change_digest')}

    def result(state: str, stage: str, reason: str = 'unknown') -> dict[str, object]:
        return dict(fields, state=state, phase=stage, reason=reason)

    if phase == 'repair_required':
        return result('drift', 'blocked', 'repair_required')
    if phase in ('registering', 'waiting', 'draining', 'installing'):
        fields.update(expires_at=expires, updated_at=updated or request.get('created_at'))
        if phase == 'installing':
            return result('pending', 'installing')
        if expires and expires <= now:
            return result('drift', 'cancelled', 'expired')
        if phase == 'draining':
            return result('pending', 'waiting', 'draining')
        return result('pending', str(phase), 'busy' if request.get('last_failure') else 'unknown')
    if path.exists() and phase not in ('success', 'failed', 'cancelled'):
        return result('unknown', 'blocked', 'check_failed')

    # A terminal receipt cannot dismiss a later observation of drift.
    # A fast install may finish and be rechecked between two publisher samples.
    verified = verification.get('result') == 'verified'
    confirmed = (event == 'current' and phase == 'success' and verified
                 and check.get('revision') == verification.get('approved_head'))
    if updated and (updated >= (checked or 0) or (confirmed and now - updated <= 90)):
        fields.update(updated_at=updated, expires_at=expires)
        if phase == 'success':
            if not verified:
                return result('unknown', 'blocked', 'unverified')
            fields.update(revision=verification.get('approved_head'), changes=[], change_count=0, digest=None,
                          checked_at=max(updated, checked or 0))
            return result('current', 'success')
        if phase in ('failed', 'cancelled'):
            reason = 'expired' if phase == 'cancelled' and expires and updated >= expires else 'unknown'
            return result('drift', str(phase), reason)
    if event in ('current', 'retiming completed') and checked:
        return result('current', 'current')
    if event == 'authorization required':
        if 'configuration-conflicts' in names:
            return result('drift', 'blocked', 'conflicts')
        return result('drift', 'authorization_required')
    if event == 'blocked by version patch':
        return result('drift', 'blocked', 'patch')
    if event == 'blocked by installation transaction':
        return result('drift', 'blocked', 'transaction')
    if event in ('automatic retiming failed; manual recovery required', 'check or retiming failed'):
        return result('unknown', 'blocked', 'check_failed')
    # Older checks lack a timestamp or a bound revision. Preserve their display-only format.
    return {'state': 'drift' if event in ('changed', 'required', 'approval_required') else 'unknown',
            'checked_at': checked}


def decode_status(data: Mapping[str, object], *, host: str, now: float) -> HostStatus | None:
    """Validate the host provenance, schema and timestamp, and project safe fields."""
    sampled_at = _number(data.get('sampled_at'))
    generation = _number(data.get('generation'))
    if (type(data.get('schema')) is not int or data['schema'] != 1 or data.get('source_host') != host
            or not host or generation is None or sampled_at is None
            or not 0 < generation <= sampled_at <= now + 10):
        return None
    available = data.get('capabilities')
    capabilities = ['host_summary']
    if isinstance(available, list) and 'remote_inspect' in available:
        capabilities.append('remote_inspect')
    installation = _mapping(data.get('installation'))
    git = _mapping(data.get('git'))
    queue = _mapping(data.get('queue'))
    rollback = _mapping(data.get('rollback'))
    backup = _mapping(data.get('backup'))
    resources = _mapping(data.get('resources'))
    gpus = resources.get('gpus')
    cards: list[dict[str, object]] = []
    if isinstance(gpus, list):
        for entry in gpus[:16]:
            card = _mapping(entry)
            index = _integer(card.get('index'))
            if index is None:
                continue
            cards.append({'index': index, 'used_mib': _number(card.get('used_mib')),
                          'total_mib': _number(card.get('total_mib')),
                          'utilization': _number(card.get('utilization'), maximum=100)})
    services = {}
    reported_services = _mapping(data.get('services'))
    for key in _SERVICE_NAMES:
        if service := _mapping(reported_services.get(key)):
            services[key] = {'status': _enum(service.get('status'), _SERVICE_STATES),
                             'last_completed_at': _number(service.get('last_completed_at')),
                             'next_at': _number(service.get('next_at'))}
    return {
        'schema': 1, 'source_host': host, 'sampled_at': sampled_at, 'generation': generation,
        'capabilities': capabilities,
        'installation': _installation_fields(installation),
        'git': {'checkout': _revision(git.get('checkout')), 'upstream': _revision(git.get('upstream')),
                'upstream_sampled_at': _number(git.get('upstream_sampled_at')),
                'running_revision': _revision(git.get('running_revision'))},
        'queue': {'status': _enum(queue.get('status'), _SERVICE_STATES),
                  'queued': _integer(queue.get('queued')), 'running': _integer(queue.get('running')),
                  'reason': _enum(queue.get('reason'), _WAIT_REASONS),
                  'checked_at': _number(queue.get('checked_at'))},
        'services': services,
        'rollback': {'state': _enum(rollback.get('state'), {'clear', 'protected', 'needs_review'}),
                     'request_id': _token(rollback.get('request_id')),
                     'trusted': _integer(rollback.get('trusted')), 'cutoff': _integer(rollback.get('cutoff')),
                     'derived_start': _integer(rollback.get('derived_start'))},
        'backup': {'phase': _enum(backup.get('phase'), _BACKUP_PHASES),
                   'checked_at': _number(backup.get('checked_at')),
                   'last_commit': _integer(_mapping(backup.get('last_commit')).get('seq')
                                           if isinstance(backup.get('last_commit'), dict) else backup.get('last_commit')), 'gaps': _integer(backup.get('gaps')),
                   'error': backup.get('error') is True,
                   'state_base_sequence': _integer(backup.get('state_base_sequence')),
                   'state_published_at': _number(backup.get('state_published_at')),
                   'state_error': backup.get('state_error') is True,
                   'recovery_verified_at': _number(backup.get('recovery_verified_at'))},
        'resources': {'sampled_at': _number(resources.get('sampled_at')),
                      'cpu_percent': _number(resources.get('cpu_percent'), maximum=100),
                      'memory_percent': _number(resources.get('memory_percent'), maximum=100),
                      'disk_percent': _number(resources.get('disk_percent'), maximum=100),
                      'gpu_state': _enum(resources.get('gpu_state'), {'available', 'unavailable', 'partial'}),
                      'gpus': cards},
    }


def _queue(business: Mapping[str, object], runtime: Path) -> dict[str, object]:
    idle = _mapping(_mapping(business.get('services')).get('idle_worklist'))
    training = idle.get('training')
    phases = [_mapping(entry).get('phase') for entry in training] if isinstance(training, list) else None
    state = _read(runtime / 'task_watchdog' / 'state.json')
    job = _mapping(_mapping(state.get('jobs')).get('idle_worklist'))
    stats = _mapping(job.get('stats'))
    reason = stats.get('idle_worklist')
    checked_at = _number(job.get('last_success_at')) if not job.get('last_error') else None
    cause = 'unknown'
    if checked_at is not None and checked_at >= time.time() - 180 and isinstance(reason, str):
        if reason in ('queued or active', 'no eligible schedules'):
            cause = {'queued or active': 'busy', 'no eligible schedules': 'no_eligible_schedules'}[reason]
        elif reason == 'fit lock occupied':
            cause = 'busy'
        elif reason.startswith('GPU memory busy: '):
            cause = 'gpu_memory'
        elif reason == 'autofix maintenance pending':
            cause = 'maintenance'
        elif reason == 'waiting for training scheduler mode transition':
            cause = 'mode_transition'
        elif reason.startswith('waiting for ') and reason.removeprefix('waiting for ') in ('installation', 'patch', 'git', 'production'):
            cause = 'maintenance'
    if business.get('paused_until'):
        reason = 'paused'
        checked_at = _number(business.get('sampled_at'))
    else:
        reason = cause
    return {'status': idle.get('status'), 'queued': phases.count('queued') if phases is not None else None,
            'running': sum(phase in ('starting', 'running', 'terminating', 'finalizing') for phase in phases)
            if phases is not None else None, 'reason': reason, 'checked_at': checked_at}


def _rollback(root: Path) -> dict[str, object]:
    directory = state_dir(root)
    try:
        pending = rollback_request(directory)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return {'state': 'needs_review'}
    if pending is None:
        return {'state': ('needs_review' if rollback_active(directory) else 'clear') if directory.is_dir() else 'unknown'}
    return {'state': 'protected', 'request_id': pending.id, 'trusted': pending.window.trusted,
            'cutoff': pending.window.cutoff, 'derived_start': pending.window.derived_start}


def _backup(runtime: Path) -> dict[str, object]:
    directory = runtime / 'baidu_backup'
    if not (directory / 'enabled').is_file():
        return {'phase': 'awaiting_activation'}
    previous = _read(directory / 'status.json')
    if not previous:
        return {'phase': 'awaiting_first_tick'}
    uploaded = _read(directory / 'runtime-state-status.json')
    return {**previous, 'error': bool(previous.get('error')), 'state_base_sequence': uploaded.get('base_sequence'),
            'state_published_at': uploaded.get('published_at'),
            'state_error': bool(_read(directory / 'runtime-state-error.json'))}


def publish_host_status(config: Config, root: Path, runtime: Path, private: Path, *,
                        business: Mapping[str, object]) -> None:
    """Publish once per due interval under the existing remote publisher lock."""
    import psutil

    now = time.time()
    attempt = private / 'host-status-attempt.json'
    previous = _number(_read(attempt).get('sampled_at'))
    if previous is not None and 0 <= now - previous < _SAMPLE_INTERVAL:
        return
    try:
        atomic_json(attempt, {'sampled_at': now})
        try:
            folder = host_directory(config.shared_root, config.source_host)
        except (OSError, ValueError) as exc:
            logger.warning('Host status destination unavailable: %s', type(exc).__name__)
            folder = None
        patch = _read(folder / 'version-patch.json') if folder is not None else {}
        checkout = _mapping(patch.get('git'))
        upstream = _mapping(patch.get('upstream'))
        capabilities = ['host_summary']
        try:
            if publisher_pairings(config):
                capabilities.append('remote_inspect')
        except (OSError, ValueError):
            pass
        raw: dict[str, object] = {
            'capabilities': capabilities,
            'schema': 1, 'source_host': config.source_host, 'sampled_at': now, 'generation': psutil.boot_time(),
            'git': {'checkout': checkout.get('revision'), 'upstream': upstream.get('revision'),
                    'upstream_sampled_at': upstream.get('sampled_at')},
            'installation': _installation(root, runtime, now),
            'queue': _queue(business, runtime), 'services': business.get('services'),
            'rollback': _rollback(root), 'backup': _backup(runtime),
        }
        resource = None
        try:
            resource = sample_resources(root)
            raw['resources'] = {
                'sampled_at': resource.sampled_at, 'cpu_percent': resource.cpu_percent,
                'memory_percent': resource.memory[2] if resource.memory else None,
                'disk_percent': resource.disk[2] if resource.disk else None,
                'gpu_state': ('partial' if resource.errors else 'available') if resource.gpus else 'unavailable',
                'gpus': [{'index': int(gpu.index), 'used_mib': gpu.used_mib, 'total_mib': gpu.total_mib,
                          'utilization': gpu.utilization} for gpu in resource.gpus[:16] if gpu.index.isascii()
                         and gpu.index.isdecimal() and len(gpu.index) <= 3],
            }
        except (OSError, ValueError, psutil.Error):
            raw['resources'] = {'gpu_state': 'unavailable'}
        summary = decode_status(raw, host=config.source_host, now=time.time())
        if resource is not None:
            from .gpu_accounting import collect_gpu_time

            evidence = None
            if not business.get('paused_until') and _mapping(raw['rollback']).get('state') == 'clear':
                watchdog = _read(runtime / 'task_watchdog' / 'state.json')
                job = _mapping(_mapping(watchdog.get('jobs')).get('idle_worklist'))
                if not job.get('last_error'):
                    evidence = _mapping(job.get('stats')).get('gpu_waiting')
            collect_gpu_time(resource, runtime, folder / 'gpu-time' if folder is not None else None,
                             config.source_host, evidence=evidence)
        if summary is not None and folder is not None:
            RUNTIME_STATE.publish_json(folder / FILENAME, dict(summary))
    except (OSError, ValueError, psutil.Error) as exc:
        logger.warning('Could not publish host status: %s', type(exc).__name__)


def read_host_status(path: Path, *, host: str, now: float) -> HostStatus | None:
    """Read the compact summary without any access to the server or live stores."""
    try:
        path = real_tree(path)
    except ValueError:
        return None
    return decode_status(_read(path, limit=_MAX_SNAPSHOT), host=host, now=now)
