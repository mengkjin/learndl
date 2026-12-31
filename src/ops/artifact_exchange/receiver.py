"""Validate incoming packages, commit business files and acknowledge durable receipts."""
from __future__ import annotations

import contextlib
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

from src.shared.artifact_config import Config, ROOT
from src.shared.artifact_sandbox import sandboxed
from src.shared.file_ops import atomic_json, file_sha256 as digest, fsync_dir, real_tree
from . import member_delta
from .core import (
    CATEGORIES, _target, archive_target, checked_entries, exchange_category, experiment_members,
    file_lock, locked, received_member, route, valid_category,
)
from .manifest import production_members, safe_path, validate_model_members
from .share import PACKAGES, component

__all__ = ['receive']


def _verify_target(target, manifest):
    if json.loads((target / 'source.json').read_text()) != manifest:
        raise ValueError('Existing target has different provenance')
    experiments = experiment_members(manifest)
    for item in manifest['files']:
        p = real_tree(target / received_member(manifest, item['path'], experiments, folder=target))
        if p.stat().st_size != item['size'] or digest(p) != item['sha256']:
            raise ValueError('Existing target content differs; package retained')


def _receive(archive, config):
    real_tree(archive)
    archive_hash = digest(archive)
    with zipfile.ZipFile(archive) as z:
        entries = checked_entries(z, config)
        if z.getinfo('manifest.json').file_size > 16 * 1024**2:
            raise ValueError('Oversized manifest')
        manifest = json.loads(z.read('manifest.json'))
        if manifest['schema_version'] not in (1, 2):
            raise ValueError('Unsupported schema')
        target = archive_target(manifest, config)
        production = manifest['category'] == 'production'
        if production:
            production_members(manifest)
        if manifest['category'] == 'model_training' and (config.state / 'migrations/model-layout-0.7.23.pending.json').exists():
            raise ValueError('Model layout migration awaits verification; retry delivery afterwards')
        build_update = 'model_build' in manifest
        if build_update:
            validate_model_members(manifest)
        experiments = experiment_members(manifest)
        expected_route = (Path(manifest['category']) / manifest['experiment_dir'] if manifest['schema_version'] == 2
                          else route(manifest['kind'], manifest['category']))
        routes = {expected_route}
        if manifest['schema_version'] == 2:
            routes.add(Path(exchange_category(manifest['category'])) / manifest['experiment_dir'])
            if manifest['category'] == 'model_training':
                routes.add(Path('model') / manifest['experiment_dir'])
        if archive.parent.relative_to(config.inbox) not in routes:
            raise ValueError('Route mismatch')
        listed = {}
        for item in manifest['files']:
            safe_path(item['path'])
            if item['path'].casefold() == 'source.json' or item['path'] in listed:
                raise ValueError('Reserved or duplicate manifest member')
            listed[item['path']] = item
        legacy_update = False
        if manifest['category'] == 'model_training' and not build_update:
            from .model_builds import LEGACY_LOG_MEMBERS

            legacy_update = (bool(LEGACY_LOG_MEMBERS.intersection(listed))
                             or (config.state / 'model_builds_ready.json').is_file())
        mapped = {name: received_member(manifest, name, experiments) for name in listed}
        paths = {str(p).casefold() for p in mapped.values()}
        if len(paths) != len(mapped) or any(str(parent).casefold() in paths
                                           for p in mapped.values() for parent in p.parents):
            raise ValueError('Overlapping received artifact paths')
        patches = member_delta.validate(config, manifest, z.getinfo('manifest.json').file_size)
        expected = {'manifest.json', *(member_delta.wire_path(f) for f in listed.values())}
        if not listed or set(i.filename for i in entries) != expected:
            raise ValueError('Manifest/payload mismatch')
        receipt = config.state / 'received' / (manifest['id'] + '.json')
        previous = json.loads(receipt.read_text()) if receipt.exists() else None
        if previous and previous['sha256'] != archive_hash:
            raise ValueError('Package ID reused with different content')
        if build_update:
            from .model_builds import deletion_record

            deleted = deletion_record(config, manifest['host'], manifest['model_build']['fingerprint'])
            if deleted.is_file():
                return _finish_receive(config, archive, archive_hash, manifest, deleted)
        if previous and production:
            from .production_delta import acknowledge_production

            acknowledge_production(config, manifest, previous.get('files', []))
            return _finish_receive(config, archive, archive_hash, manifest, previous['target'])
        if previous and (build_update or legacy_update):
            from .model_builds import locate_build

            stored = real_tree(previous['target'])
            current = locate_build(config, manifest, stored)
            if stored != current:
                atomic_json(receipt, previous | {'target': str(current)})
            return _finish_receive(config, archive, archive_hash, manifest, str(current))
        if previous and manifest.get('host') == config.source_host:
            legacy = config.results / 'custom/legacy' / _target(manifest, config).relative_to(config.results)
            if previous['target'] == str(legacy):
                target = real_tree(legacy)
        if previous and manifest['schema_version'] == 2 and manifest.get('category') in ('model_training', 'mail_archive'):
            return _finish_receive(config, archive, archive_hash, manifest, target)
        if patches and build_update:
            from .model_builds import locate_build

            target = locate_build(config, manifest, target)
        staging_parent = config.state if production else target.parent
        staging_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=staging_parent, prefix='.receive-') as tmp:
            staging = Path(tmp) / 'result'
            staging.mkdir()
            missing = None
            for name, item in listed.items():
                wire = item.get('delta', item)
                info = z.getinfo(member_delta.wire_path(item))
                if info.file_size != wire['size']:
                    raise ValueError('Manifest size mismatch')
                p = staging / mapped[name]
                p.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, p.open('xb') as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                    dst.flush()
                    os.fsync(dst.fileno())
                if digest(p) != wire['sha256']:
                    raise ValueError('Payload checksum mismatch')
                if 'delta' in item and build_update:
                    try:
                        member_delta.restore(config, manifest, archive_hash, item, target / mapped[name], p)
                    except member_delta.MissingBaseError as exc:
                        missing = exc
                        continue
                if name in experiments:
                    with zipfile.ZipFile(p) as inner:
                        checked_entries(inner, config)
                        if inner.testzip() is not None:
                            raise ValueError('Damaged experiment archive')
            if missing is not None:
                raise missing
            if production:
                from .production import install
                from .production_delta import acknowledge_production

                files = []
                result = install(config, manifest, staging, mapped, receipt_files=files, archive_hash=archive_hash)
                atomic_json(receipt, {'id': manifest['id'], 'sha256': archive_hash, 'files': files, **result})
                acknowledge_production(config, manifest, files)
                return _finish_receive(config, archive, archive_hash, manifest, result['target']) | result
            if build_update or legacy_update:
                from .model_builds import adopt_history, apply_update, legacy_target, locate_build

                if legacy_update:
                    target = locate_build(config, manifest, legacy_target(target.parent, manifest))
                else:
                    origin = target
                    target = locate_build(config, manifest, origin)
                if build_update and manifest.get('adopt_legacy'):
                    monitor = ROOT / '.local_resources/learndl_monitor'
                    with contextlib.ExitStack() as stack:
                        for folder in (monitor / 'model_preview', monitor / 'experiments'):
                            if folder.is_dir():
                                stack.enter_context(file_lock(folder / 'operations.lock'))
                        target = adopt_history(target, manifest, config, monitor, origin)
                apply_update(target, staging, manifest, mapped, experiments, legacy=legacy_update, normalize=True)
                atomic_json(receipt, {'id': manifest['id'], 'sha256': archive_hash, 'target': str(target)})
                return _finish_receive(config, archive, archive_hash, manifest, target)
            atomic_json(staging / 'source.json', manifest)
            for directory in sorted((p for p in staging.rglob('*') if p.is_dir()), reverse=True):
                fsync_dir(directory)
            fsync_dir(staging)
            if target.exists():
                _verify_target(target, manifest)
            else:
                staging.rename(target)
                fsync_dir(target.parent)
        atomic_json(receipt, {'id': manifest['id'], 'sha256': archive_hash, 'target': str(target)})
    return _finish_receive(config, archive, archive_hash, manifest, target)


def _finish_receive(config, archive, archive_hash, manifest, target):
    if digest(archive) != archive_hash:
        raise ValueError('Package changed before cleanup')
    member_delta.acknowledge(config, manifest, archive_hash, Path(target))
    PACKAGES.remove(archive, after='on_receive')
    return {'status': 'received', 'id': manifest['id'], 'target': str(target)}


def _prune_empty_routes(config):
    """Remove only empty protocol route directories, never the inbox or share root."""
    errors = []

    def remove(directory):
        try:
            real_tree(directory)
            directory.rmdir()  # Atomic emptiness check; concurrent arrivals win.
        except (FileNotFoundError, ValueError):
            pass
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR):
                errors.append({'status': 'cleanup_failed', 'directory': str(directory), 'error': str(exc)})

    for category in sorted(config.inbox.glob('*')):
        if category.is_symlink() or not category.is_dir():
            continue
        if category.name in ('tensorboard', 'optuna'):
            remove(category)  # Legacy v1 routes have no experiment level.
        elif category.name == 'reports' or valid_category(category.name):
            for experiment in sorted(category.glob('*')):
                if experiment.is_symlink() or not experiment.is_dir():
                    continue
                if (experiment.name in CATEGORIES if category.name == 'reports' else
                        not experiment.name.startswith('.') and component(experiment.name) == experiment.name):
                    remove(experiment)
            remove(category)
    return errors


def receive(config: Config):
    if sandboxed() or not config.enabled or config.role != 'receiver':
        return []
    output = []
    with locked(config, 'receive'):
        PACKAGES.require_share(config.shared_root)
        real_tree(config.inbox)
        for p in sorted(config.inbox.rglob('*.transfer.zip')):
            try:
                output.append(_receive(p, config))
            except Exception as exc:
                output.append({'status': 'failed', 'file': str(p), 'error': str(exc)})
        if config.trading_ports_mail_dir is not None:
            from .trading_ports_mail import deliver

            try:
                output.extend(deliver(config, config.trading_ports_mail_dir))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                output.append({'status': 'failed', 'target': str(config.trading_ports_mail_dir), 'error': str(exc)})
        output.extend(_prune_empty_routes(config))
        from src.ops.tasks.remote_archive import receive_task_logs
        output.extend(receive_task_logs(config))
        atomic_json(config.state / 'last_receive.json', output)
    return output
