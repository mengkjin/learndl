"""Execute confirmed model build operations on their source server."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import shutil
import json
from datetime import datetime, timezone
from typing import TypedDict, NotRequired
from zipfile import BadZipFile, ZipFile

import portalocker
import yaml

from src.automation.artifact_exchange.core import component
from src.automation.artifact_exchange.model_builds import load
from src.shared.file_ops import atomic_bytes, atomic_json, fsync_dir, real_tree
from src.shared.model_provenance import metadata_path, read_properties

from .inventory import ModelManagementContext
from .operations import MOVE_JOURNAL, _ensure_idle
from .planning import renamed_model, same_model_type
from .build_archive import pack_build, pack_retired, restore_build, verify_build
from . import policy

__all__ = ['apply_ticket']


class _Result(TypedDict):
    name: str
    archived: bool
    package: NotRequired[str]
    paused: NotRequired[bool]
    deleted: NotRequired[bool]
    retired_at: NotRequired[str]
    reason: NotRequired[str]
    server_bytes: NotRequired[int]
    snapshot_bytes: NotRequired[int]


def _fingerprint(path):
    return read_properties(metadata_path(path, 'property.jsonl')).get('build', {}).get('fingerprint')


def _move(source: Path, target: Path) -> None:
    # Both supported source platforms have a no-replace directory rename.
    import ctypes
    import os
    import sys

    system = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(source), os.fsencode(target)
    if sys.platform == 'darwin':
        status = system.renamex_np(old, new, 4)  # RENAME_EXCL
    elif sys.platform.startswith('linux'):
        status = system.renameat2(-100, old, -100, new, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise ValueError('Model tickets require an atomic no-replace rename')
    if status:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))
    fsync_dir(source.parent)
    fsync_dir(target.parent)


def _configuration_updates(target: Path, name: str) -> list[tuple[Path, bytes]]:
    from src.res.model.util.core.basic import parse_model_input

    clean_name = parse_model_input(name)['model_clean_name']
    updates = []
    for kind in ('model', 'schedule'):
        path = real_tree(target / 'configs' / (kind + '.yaml'))
        if path.is_file():
            try:
                values = yaml.safe_load(path.read_text())
            except yaml.YAMLError as exc:
                raise ValueError(f'Invalid {kind} configuration') from exc
            if not isinstance(values, dict):
                raise ValueError(f'Invalid {kind} configuration')
            if values.get('model.name') != clean_name:
                values['model.name'] = clean_name
                updates.append((path.relative_to(target), yaml.safe_dump(
                    values, sort_keys=False, allow_unicode=True).encode()))
    return updates


def _cleanup_packages(context, identity, keep=None):
    root = context.model_archive / 'build_packages'
    packages = []
    for folder in root.glob(f"*/{identity['build']}/{identity['fingerprint']}"):
        for path in real_tree(folder).glob('*.zip'):
            if path == keep:
                continue
            with ZipFile(real_tree(path)) as archive:
                if json.loads(archive.read('manifest.json'))['identity'] != identity:
                    raise OSError('Archive fingerprint conflict')
            packages.append(path)
    for path in packages:
        path.unlink()
        fsync_dir(path.parent)


def _finish_cleanup(context, packed, identity):
    if packed.get('retired_at'):
        try:
            _cleanup_packages(context, identity, None if packed.get('deleted') else Path(packed['package']))
        except (ValueError, KeyError, BadZipFile) as exc:
            raise OSError('Pending cleanup of earlier archives') from exc
    if discard_path := packed.get('discard'):
        discard = real_tree(discard_path)
        if discard.is_dir() and discard.name == '.ticket-' + packed['id']:
            shutil.rmtree(discard)
            fsync_dir(discard.parent)


def _plan(context, request, packed, *, retry=False):
    from src.res.model.util.core.model_path import ModelPath, source_models

    if request.get('prior_ticket') != (packed['id'] if packed else None):
        raise ValueError('Server build state changed. Review a new ticket.')
    fp = request['fingerprint']
    if packed and (packed.get('deleted') or (packed.get('retired_at') and request['operation'] != 'purge')):
        raise ValueError('This build is permanently retired')
    matches = [(model.full_name, path, bool(stamp)) for model, path, stamp in source_models(context.model_root)
               if not (path / '.build-preview-only').exists() and _fingerprint(path) == fp]
    if len(matches) > 1 or (matches and packed and packed['archived']):
        raise ValueError('More than one source location matches the build fingerprint')
    operation = request['operation']
    if matches:
        name, source, archived = matches[0]
        identity = read_properties(metadata_path(source, 'property.jsonl')).get('build', {})
        if identity.get('name') != request['build']:
            raise ValueError('Build name does not match the source identity')
    elif packed and packed['archived']:
        name, source, archived = packed['name'], Path(packed['package']), True
    else:
        raise ValueError('Source build was not found')
    if name != request['name']:
        raise ValueError(f'Source name changed to {name}. Review a new ticket.')
    if source.is_dir() and operation != 'retire':
        policy.check_restore(source, fp)
    if operation == 'purge':
        if not packed or not packed.get('retired_at') or not archived or source.is_dir():
            raise ValueError('Only a retired build can be permanently deleted')
        if datetime.now(timezone.utc) < policy.purge_after(packed['retired_at']):
            raise ValueError('Seven-day retention period has not elapsed')
        try:
            with ZipFile(real_tree(source)) as archive:
                manifest = json.loads(archive.read('manifest.json'))
                retirement = json.loads(archive.read('model/metadata/model_retirement.json'))
                if (manifest['identity'] != {k: request[k] for k in ('host', 'build', 'fingerprint')}
                        or manifest['snapshot'] or retirement['build'] != fp):
                    raise ValueError('Retired package identity mismatch')
        except (BadZipFile, KeyError) as exc:
            raise ValueError('Invalid retired package') from exc
    if operation in ('pause', 'enable'):
        if archived:
            raise ValueError('Automatic updates require an active build')
        policy.check_production(name)
        return dict(source=str(source), target=str(source), source_was_dir=True)
    if operation == 'archive' and not source.is_dir():
        raise ValueError('This build is already packed')
    if operation == 'restore_archive' and not archived:
        raise ValueError('This build is already active')
    if operation in ('rename', 'renumber') and archived:
        raise ValueError('Restore this build before changing its name or number')
    target_name = request['target']
    if not same_model_type(name, target_name) or (operation in ('archive', 'retire', 'purge') and target_name != name):
        raise ValueError('The proposed model name changes its type or framework')
    if operation in ('rename', 'renumber') and renamed_model(name, operation, request['value']) != target_name:
        raise ValueError('The proposed name does not match the requested name or number')
    policy.check_references(target_name, fp)
    if operation != 'restore_archive':
        policy.check_downstream(name, fp)
    if operation == 'purge':
        return dict(source=str(source), target=str(source), source_was_dir=False)
    if target_name != name:
        policy.check_references(name)
    if operation in ('archive', 'retire'):
        target = context.model_archive / 'build_packages' / component(name) / request['build'] / fp / (request['id'] + '.zip')
    else:
        model = ModelPath(target_name)
        root = ModelPath(name).base.parent.name
        target = context.model_root / root / model.base.name
    source, target = real_tree(source), real_tree(target)
    if target.exists() and not (retry and operation in ('archive', 'retire')):
        raise ValueError(f'Target is occupied: {target_name}')
    return {'source': str(source), 'target': str(target), 'source_was_dir': source.is_dir()}


def apply_ticket(context: ModelManagementContext, request: dict, state: Path) -> dict:
    """Resume a journaled operation or perform a checked build transition."""
    operation = request['operation']
    identity = {key: request[key] for key in ('host', 'build', 'fingerprint')}
    state.mkdir(parents=True, exist_ok=True)
    record = state / (request['fingerprint'] + '.json')
    journal = state / (request['fingerprint'] + '.pending')
    packed = load(record)
    ticket_id = request['id']
    if packed and packed['id'] == ticket_id:
        # A crash can leave the journal after the durable commit.
        _finish_cleanup(context, packed, identity)
        journal.unlink(missing_ok=True)
        return packed['result']
    pending = load(journal)
    if pending and pending['id'] != ticket_id:
        if load(state.parent / 'completed' / (pending['id'] + '.json')):
            journal.unlink()
            pending = None
        else:
            raise BlockingIOError('An earlier ticket for this build is being recovered')
    if (context.state / MOVE_JOURNAL).exists() or (context.state / 'undo_move.json').exists():
        raise BlockingIOError('An earlier local model move is being recovered')
    if not pending or operation != 'archive':
        policy.validate_confirmation(request)
    paths = pending or _plan(context, request, packed)
    source, target = real_tree(paths['source']), real_tree(paths['target'])
    discard = real_tree(source.with_name('.ticket-' + ticket_id))
    stage = real_tree(target.with_name('.ticket-' + ticket_id))
    from src.automation.scheduling.model_dependency_changes import dependency_change

    marker = '.model-ticket'
    packing = operation in ('archive', 'retire')
    fp = request['fingerprint']
    result: _Result
    with ExitStack() as locks:
        root = source if source.is_dir() else target
        if operation != 'restore_archive' or source.is_dir():
            held = discard if discard.is_dir() else root
            if held.is_dir():
                locks.enter_context(portalocker.Lock(str(real_tree(held / '.lifecycle.lock')), timeout=0))
                _ensure_idle(context, held)
        recovering_archive = packing and pending and discard.is_dir()
        if pending and not recovering_archive and (packing or source == target or not target.exists()):
            if _plan(context, request, packed, retry=True) | {'id': ticket_id} != pending:
                raise ValueError('The pending model operation changed location')
        if recovering_archive and _fingerprint(discard) != request['fingerprint']:
            raise OSError('Staged model identity differs from the pending archive')
        if not recovering_archive and source.is_dir() and _fingerprint(source) != request['fingerprint']:
            raise ValueError('Source build changed')
        if operation in ('pause', 'enable') and not source.is_dir():
            raise ValueError('The active build disappeared')
        locks.enter_context(dependency_change(source, target))
        target.parent.mkdir(parents=True, exist_ok=True)
        if not pending:
            atomic_json(journal, paths | {'id': ticket_id})
        if operation in ('pause', 'enable'):
            paused = operation == 'pause'
            policy.set_paused(source, fp, paused)
            result = _Result(name=request['name'], archived=False, paused=paused)
        elif operation == 'purge':
            assert packed is not None
            result = _Result(name=request['name'], archived=True, deleted=True,
                             retired_at=packed['retired_at'], reason=packed['reason'])
        elif operation == 'retire':
            retired_at = datetime.now(timezone.utc).isoformat()
            receipt = dict(build=fp, reason=request['value'], retired_at=retired_at)
            original = discard if recovering_archive else source
            try:
                pack_retired(original, target, identity, receipt)
            except (BadZipFile, KeyError, ValueError) as exc:
                if recovering_archive:
                    raise OSError('Staged model retained for retirement recovery') from exc
                raise ValueError(f'Cannot retire build: {exc}') from exc
            if not recovering_archive and source.is_dir():
                _move(source, discard)
            result = _Result(name=request['name'], archived=True, package=str(target),
                             retired_at=retired_at, reason=request['value'], snapshot_bytes=0)
        elif operation == 'archive':
            if recovering_archive:
                if target.exists():
                    try:
                        verify_build(target, discard, identity, include_snapshot=request['include_snapshot'])
                    except (BadZipFile, ValueError, KeyError) as exc:
                        raise OSError('Staged model retained: cannot verify its archive package') from exc
                else:
                    pack_build(discard, target, identity, include_snapshot=request['include_snapshot'])
            elif not discard.exists():
                if not source.is_dir():
                    raise ValueError('Model directory disappeared before archive commit')
                pack_build(source, target, identity, include_snapshot=request['include_snapshot'])
                _move(source, discard)
            else:
                raise OSError('Archive staging path already exists')
            if not target.is_file():
                raise OSError('The verified archive package is missing; restore the archive before retrying')
            result = {'name': request['name'], 'archived': True, 'package': str(target)}
        else:
            if not target.exists():
                if source.is_dir():
                    updates = _configuration_updates(source, request['target'])
                    if operation == 'restore_archive':
                        policy.set_paused(source, fp, True)
                    _move(source, target)
                else:
                    if stage.exists():
                        shutil.rmtree(stage)
                    try:
                        restore_build(source, stage, identity)
                        if _fingerprint(stage) != request['fingerprint']:
                            raise ValueError('Unpacked build has a different fingerprint')
                        policy.check_restore(stage, fp)
                        policy.set_paused(stage, fp, True)
                        for relative, content in _configuration_updates(stage, request['target']):
                            atomic_bytes(stage / relative, content)
                        atomic_json(stage / marker, ticket_id)
                        _move(stage, target)
                    except (BadZipFile, KeyError) as exc:
                        raise ValueError('The build package is damaged') from exc
                    finally:
                        if stage.exists():
                            shutil.rmtree(stage)
                    updates = []
            elif pending and (load(target / marker) == ticket_id
                              or (not source.exists() and paths['source_was_dir']
                                  and _fingerprint(target) == request['fingerprint'])):
                updates = _configuration_updates(target, request['target'])
            else:
                raise ValueError(f'Target is occupied: {request["target"]}')
            for relative, content in updates:
                atomic_bytes(target / relative, content)
            result = _Result(name=request['target'], archived=False,
                             paused=operation == 'restore_archive' or bool((packed or {}).get('paused')))
        if packing:
            result['server_bytes'] = target.stat().st_size
            if operation == 'archive':
                with ZipFile(target) as archive:
                    result['snapshot_bytes'] = sum(item.file_size for item in archive.infolist()
                                                   if item.filename.startswith('model/snapshot/'))
        committed = result | {'id': ticket_id, 'result': result,
                              'discard': str(discard) if packing and paths['source_was_dir'] else None}
        atomic_json(record, committed)
        _finish_cleanup(context, committed, identity)
        if not packing and operation in ('restore_archive', 'rename', 'renumber'):
            (target / marker).unlink(missing_ok=True)
        journal.unlink(missing_ok=True)
    return dict(result)
