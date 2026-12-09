"""Create and verify server-local model archives before changing live directories."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import stat
from zipfile import ZIP_DEFLATED, ZipFile

from src.automation.artifact_exchange.core import digest, safe_path
from src.shared.file_ops import fsync_dir, real_tree
from src.shared.model_provenance import METADATA_PATHS, metadata_path

__all__ = ['pack_build', 'restore_build', 'verify_build']


def _raise_read_error(error: OSError) -> None:
    raise error


def _inventory(source: Path, include_snapshot: bool):
    preserved_metadata = {metadata_path(source, name).relative_to(source).as_posix()
                          for name in METADATA_PATHS}
    files = []
    directories = []
    for current, dirs, names in os.walk(source, onerror=_raise_read_error):
        base = Path(current)
        if base == source / 'snapshot' and not include_snapshot:
            dirs.clear()
            names = [name for name in names if 'snapshot/' + name in preserved_metadata]
        for name in sorted(dirs + names):
            path = real_tree(base / name)
            relative = path.relative_to(source).as_posix()
            if relative in ('.lifecycle.lock', '.model-ticket'):
                continue
            if relative == 'snapshot' and not include_snapshot and not any(
                name.startswith('snapshot/') and (source / name).is_file() for name in preserved_metadata
            ):
                dirs.remove('snapshot')
                continue
            mode = path.stat().st_mode
            if stat.S_ISDIR(mode):
                directories.append(relative)
            elif stat.S_ISREG(mode):
                files.append({'path': relative, 'sha256': digest(path)})
            else:
                raise ValueError(f'Unsupported archive member: {relative}')
    return sorted(files, key=lambda item: item['path']), sorted(directories)


def verify_build(package: Path, source: Path, identity: dict, *, include_snapshot: bool) -> None:
    manifest = _read(package, identity)
    files, directories = _inventory(source, include_snapshot)
    if (manifest['snapshot'] != include_snapshot or sorted(manifest['directories']) != directories
            or sorted(manifest['files'], key=lambda item: item['path']) != files):
        raise OSError('Archive contents differ from the source model')


def pack_build(source: Path, package: Path, identity: dict, *, include_snapshot: bool) -> None:
    package.parent.mkdir(parents=True, exist_ok=True)
    temporary = package.with_suffix('.partial')
    try:
        files, directories = _inventory(source, include_snapshot)
        with ZipFile(temporary, 'w', ZIP_DEFLATED, compresslevel=3) as archive:
            for item in files:
                archive.write(real_tree(source / item['path']), 'model/' + item['path'])
            archive.writestr('manifest.json', json.dumps({
                'identity': identity, 'snapshot': include_snapshot, 'files': files, 'directories': directories,
            }))
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        verify_build(temporary, source, identity, include_snapshot=include_snapshot)
        temporary.replace(package)
        fsync_dir(package.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _read(package: Path, identity: dict, destination: Path | None = None) -> dict:
    from hashlib import sha256

    with ZipFile(real_tree(package)) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        if manifest['identity'] != identity:
            raise ValueError('Archive identity does not match this build')
        members = {item['path']: item['sha256'] for item in manifest['files']}
        if sorted(archive.namelist()) != sorted(['manifest.json', *('model/' + name for name in members)]):
            raise ValueError('Archive inventory does not match its manifest')
        if destination is not None:
            for name in manifest['directories']:
                real_tree(destination / safe_path(name)).mkdir(parents=True, exist_ok=True)
        for name, expected in members.items():
            relative = safe_path(name)
            checksum = sha256()
            with archive.open('model/' + name) as stream:
                if destination is None:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        checksum.update(block)
                else:
                    target = real_tree(destination / relative)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open('xb') as output:
                        shutil.copyfileobj(stream, output)
                        output.flush()
                        os.fsync(output.fileno())
            actual = checksum.hexdigest() if destination is None else digest(destination / relative)
            if actual != expected:
                raise ValueError(f'Archive member failed verification: {name}')
        if destination is not None:
            for directory, _, _ in os.walk(destination, topdown=False):
                fsync_dir(directory)
        return manifest


def restore_build(package: Path, destination: Path, identity: dict) -> None:
    destination.mkdir()
    _read(package, identity, destination)
