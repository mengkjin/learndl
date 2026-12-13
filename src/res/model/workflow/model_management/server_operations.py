"""Execute confirmed model build operations on their source server."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import shutil
from zipfile import BadZipFile

import portalocker
import yaml

from src.automation.artifact_exchange.core import component
from src.automation.artifact_exchange.model_builds import load
from src.shared.file_ops import atomic_bytes, atomic_json, fsync_dir, real_tree
from src.shared.model_provenance import metadata_path, read_properties

from .inventory import ModelManagementContext
from .operations import MOVE_JOURNAL, _ensure_idle
from .planning import renamed_model, same_model_type
from .build_archive import pack_build, restore_build, verify_build

__all__ = ['apply_ticket']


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
    from src.res.model.runtime.core.basic import parse_model_input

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


def _check_references(name):
    from src.proj.env.schedules import find_schedule_path
    from src.res.model.runtime.core.basic import parse_model_input
    from src.res.model.runtime.lifecycle import ModelLifecycle

    if name in ModelLifecycle.production_names():
        raise ValueError(f'Production configuration references {name}')
    schedule = find_schedule_path(parse_model_input(name)['model_clean_name'])
    if schedule:
        raise ValueError(f'A training schedule references this model: {schedule.name}')


def _plan(context, request, packed):
    from src.res.model.runtime.core.model_path import ModelPath, source_models

    if request.get('prior_ticket') != (packed['id'] if packed else None):
        raise ValueError('Server build state changed. Review a new ticket.')
    fp = request['fingerprint']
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
    if operation == 'archive' and not source.is_dir():
        raise ValueError('This build is already packed')
    if operation == 'restore_archive' and not archived:
        raise ValueError('This build is already active')
    if operation in ('rename', 'renumber') and archived:
        raise ValueError('Restore this build before changing its name or number')
    target_name = request['target']
    if not same_model_type(name, target_name) or (operation == 'archive' and target_name != name):
        raise ValueError('The proposed model name changes its type or framework')
    if operation in ('rename', 'renumber') and renamed_model(name, operation, request['value']) != target_name:
        raise ValueError('The proposed name does not match the requested name or number')
    _check_references(target_name)
    if target_name != name and operation != 'restore_archive':
        _check_references(name)
    if operation == 'archive':
        target = context.model_archive / 'build_packages' / component(name) / request['build'] / fp / (request['id'] + '.zip')
    else:
        model = ModelPath(target_name)
        root = ModelPath(name).base.parent.name
        target = context.model_root / root / model.base.name
    source, target = real_tree(source), real_tree(target)
    if target.exists():
        raise ValueError(f'Target is occupied: {target_name}')
    return {'source': str(source), 'target': str(target), 'source_was_dir': source.is_dir()}


def apply_ticket(context: ModelManagementContext, request: dict, state: Path) -> dict:
    """Resume a journaled operation or perform a checked build transition."""
    operation = request['operation']
    state.mkdir(parents=True, exist_ok=True)
    record = state / (request['fingerprint'] + '.json')
    journal = state / (request['fingerprint'] + '.pending')
    packed = load(record)
    ticket_id = request['id']
    if packed and packed['id'] == ticket_id:
        # A crash can leave the journal after the durable commit.
        if discard_path := packed.get('discard'):
            discard = real_tree(discard_path)
            if discard.is_dir() and discard.name == '.ticket-' + ticket_id:
                shutil.rmtree(discard)
                fsync_dir(discard.parent)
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
    paths = pending or _plan(context, request, packed)
    source, target = real_tree(paths['source']), real_tree(paths['target'])
    identity = {key: request[key] for key in ('host', 'build', 'fingerprint')}
    discard = real_tree(source.with_name('.ticket-' + ticket_id))
    stage = real_tree(target.with_name('.ticket-' + ticket_id))
    from src.automation.scheduling.model_dependency_changes import dependency_change

    marker = '.model-ticket'
    with ExitStack() as locks:
        root = source if source.is_dir() else target
        if operation != 'restore_archive' or source.is_dir():
            held = discard if discard.is_dir() else root
            if held.is_dir():
                locks.enter_context(portalocker.Lock(str(real_tree(held / '.lifecycle.lock')), timeout=0))
                _ensure_idle(context, held)
        recovering_archive = operation == 'archive' and pending and discard.is_dir()
        if recovering_archive and _fingerprint(discard) != request['fingerprint']:
            raise OSError('Staged model identity differs from the pending archive')
        if not recovering_archive and source.is_dir() and _fingerprint(source) != request['fingerprint']:
            raise ValueError('Source build changed')
        locks.enter_context(dependency_change(source, target))
        target.parent.mkdir(parents=True, exist_ok=True)
        if not pending:
            atomic_json(journal, paths | {'id': ticket_id})
        if operation == 'archive':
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
                    _move(source, target)
                else:
                    if stage.exists():
                        shutil.rmtree(stage)
                    try:
                        restore_build(source, stage, identity)
                        if _fingerprint(stage) != request['fingerprint']:
                            raise ValueError('Unpacked build has a different fingerprint')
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
            result = {'name': request['target'], 'archived': False}
        atomic_json(record, result | {'id': ticket_id, 'result': result,
                                      'discard': str(discard) if operation == 'archive' else None})
        if operation == 'archive' and discard.exists():
            shutil.rmtree(discard)
            fsync_dir(discard.parent)
        if operation != 'archive':
            (target / marker).unlink(missing_ok=True)
        journal.unlink(missing_ok=True)
    return result
