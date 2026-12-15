"""Read and recover immutable backup versions using only the cloud catalog."""
from __future__ import annotations

from gzip import GzipFile
from hashlib import sha256
from tempfile import SpooledTemporaryFile, TemporaryDirectory
import json
import os
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

from .remote import Baidu, RemoteError, digest
from .worker import safe_key

__all__ = ['catalog', 'restore']

MARKER = re.compile(r'(\d{16})-([a-f0-9]{32})\.json')
BLOCK = 1024**2


def _selected(key: str, prefix: str) -> bool:
    return not prefix or key == prefix or key.startswith(prefix + '/')


def _document(cloud: Baidu, ref: dict, checksum: str | None = None, prefix: str = '') -> dict:
    if checksum is None and int(ref['size']) > BLOCK:
        raise RemoteError('Unexpected cloud commit marker size')
    with SpooledTemporaryFile(max_size=16 * BLOCK) as compressed:
        calculated = sha256()
        with cloud.read(ref['fs_id'], ref['size']) as stream:
            for block in iter(lambda: stream.read(BLOCK), b''):
                calculated.update(block)
                compressed.write(block)
        if checksum and calculated.hexdigest() != checksum:
            raise RemoteError('Cloud catalog checksum mismatch')
        compressed.seek(0)
        if ref.get('encoding') == 'gzip':
            with GzipFile(fileobj=compressed, mode='rb') as decoded:
                header = decoded.readline()
                if header.endswith(b',"files":{\n'):
                    value = json.loads(header + b'}}')
                    for line in decoded:
                        entry = line.rstrip()
                        if entry == b'}}':
                            break
                        if entry:
                            for key, version in json.loads(b'{' + entry.removesuffix(b',') + b'}').items():
                                if _selected(key, prefix):
                                    value['files'][key] = version
                    else:
                        raise RemoteError('Incomplete cloud index')
                else:
                    value = json.loads(header + decoded.read())
        else:
            value = json.load(compressed)
    if value['format'] != 1:
        raise RemoteError('Unsupported backup catalog format')
    return value


def catalog(cloud: Baidu, at: int | None = None, prefix: str = '') -> dict:
    markers = []
    seen = set()
    for item in cloud.items(cloud.root + '/commits'):
        match = MARKER.fullmatch(item['path'].rsplit('/', 1)[-1])
        if match and not item['isdir']:
            sequence = int(match[1])
            if at is None or sequence <= at:
                if sequence in seen:
                    raise RemoteError('Duplicate cloud snapshot sequence')
                seen.add(sequence)
                markers.append((sequence, match[2], item))
    changes: dict[str, dict] = {}
    decided: set[str] = set()
    gaps = {}
    expected = max((sequence for sequence, *_ in markers), default=0)
    if at is not None and at not in seen:
        raise RemoteError('Requested cloud snapshot sequence does not exist')
    last = expected
    for sequence, identity, item in sorted(markers, key=lambda row: row[0], reverse=True):
        if sequence != expected:
            raise RemoteError('Missing cloud snapshot sequence')
        expected -= 1
        commit = _document(cloud, item)
        ref = commit['manifest']
        if commit['batch']['seq'] != sequence or commit['batch']['id'] != identity:
            raise RemoteError('Cloud commit identity mismatch')
        document = _document(cloud, {'fs_id': ref['fs_id'], 'size': ref['bytes'],
                                     'encoding': ref.get('encoding')}, ref['sha256'], prefix)
        if document['batch'] != commit['batch']:
            raise RemoteError('Cloud manifest identity mismatch')
        if sequence == last:
            gaps = document['gaps']
        for key, version in document['files'].items():
            safe_key(key)
            if key not in decided and _selected(key, prefix):
                changes[key] = version
                decided.add(key)
        decided.update(key for key in document['deleted'] if _selected(key, prefix))
        if document['complete_scan']:
            break
    else:
        if expected:
            raise RemoteError('Cloud backup history is incomplete')
    return {'sequence': last, 'files': changes, 'gaps': gaps}


def restore(cloud: Baidu, selected: dict, target: Path) -> int:
    if target.is_symlink() or target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ValueError('Restore destination must be an empty directory')
    if not selected:
        return 0
    target.mkdir(parents=True, exist_ok=True)
    bundles: dict[tuple[int, int, str], list[tuple[str, dict]]] = {}
    for key, version in selected.items():
        safe_key(key)
        cursor = 0
        for part in version['parts']:
            if part['offset'] != cursor or part['path'] != key:
                raise ValueError('Malformed archive member sequence')
            cursor += part['length']
            ident = part['fs_id'], part['object_bytes'], part['object_sha256']
            bundles.setdefault(ident, []).append((key, part))
        if cursor != version['fingerprint'][2]:
            raise ValueError('Incomplete file version in cloud catalog')
    with TemporaryDirectory(prefix='.restore-', dir=target) as directory:
        stage = Path(directory)
        for (fsid, size, expected), members in bundles.items():
            archive_path = stage / 'bundle'
            with cloud.read(fsid, size) as stream, archive_path.open('wb') as output:
                shutil.copyfileobj(stream, output, length=BLOCK)
            if digest(archive_path) != expected or archive_path.stat().st_size != size:
                raise RemoteError('Archive checksum mismatch')
            with ZipFile(archive_path) as archive:
                for key, part in members:
                    path = stage.joinpath(*safe_key(key).parts)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    checksum = sha256()
                    length = 0
                    with archive.open(part['member']) as source, path.open('r+b' if path.exists() else 'wb') as output:
                        output.seek(part['offset'])
                        for block in iter(lambda: source.read(BLOCK), b''):
                            checksum.update(block)
                            output.write(block)
                            length += len(block)
                    if checksum.hexdigest() != part['sha256'] or not part['sqlite'] and length != part['length']:
                        raise RemoteError(f'File content checksum mismatch for {key}')
            archive_path.unlink()
        for key, version in selected.items():
            path = stage.joinpath(*safe_key(key).parts)
            if digest(path) != version['file_sha256']:
                raise RemoteError(f'File checksum mismatch for {key}')
            if not version['parts'][0]['sqlite'] and path.stat().st_size != version['fingerprint'][2]:
                raise RemoteError(f'File size mismatch for {key}')
            path.chmod(version['fingerprint'][5] & 0o777)
            os.utime(path, ns=(version['fingerprint'][3], version['fingerprint'][3]))
        for root in ('data', 'models'):
            if (stage / root).exists():
                (stage / root).rename(target / root)
    return len(selected)
