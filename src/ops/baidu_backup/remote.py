"""Baidu transfers through the pinned SDK bridge."""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from gzip import GzipFile
from hashlib import file_digest, md5, sha256
from io import TextIOWrapper
import json
from pathlib import Path, PurePosixPath
import subprocess
import os
from typing import Any, IO, Iterator, TextIO

__all__ = ['Baidu', 'RemoteError', 'atomic_json', 'digest']

PART_BYTES = 4 * 1024 * 1024


class RemoteError(RuntimeError):
    """A transfer could not be verified."""


def _write_json(stream: TextIO, value: dict, files: Iterable[tuple[str, str]] | None) -> None:
    encoder = json.JSONEncoder(ensure_ascii=True, separators=(',', ':'), sort_keys=True)
    if files is None:
        for piece in encoder.iterencode(value):
            stream.write(piece)
        return
    stream.write(encoder.encode(value)[:-1] + ',"files":{\n')
    separator = ''
    for key, record in files:
        stream.write(separator + encoder.encode(key) + ':' + record)
        separator = ',\n'
    stream.write('\n}}')


def atomic_json(path: Path, value: dict, *, compress: bool = False,
                files: Iterable[tuple[str, str]] | None = None) -> None:
    temporary = path.with_suffix('.new')
    with temporary.open('wb') as raw:
        if compress:
            with GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=3) as zipped, TextIOWrapper(zipped, encoding='utf-8') as stream:
                _write_json(stream, value, files)
        else:
            raw.write(json.dumps(value, ensure_ascii=True, separators=(',', ':'), sort_keys=True).encode())
        raw.flush()
        os.fsync(raw.fileno())
    temporary.replace(path)
    sync_dir(path.parent)


def sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def digest(path: Path, algorithm: str = 'sha256') -> str:
    with path.open('rb') as handle:
        return file_digest(handle, algorithm).hexdigest()


class Baidu:
    """Immutable objects and bounded, resumable uploads."""

    def __init__(self, bridge: Path, state: Path, root: str, credential: Path | None = None):
        self.command = [str(bridge), str(credential or state / 'credential.json')]
        self.state = state
        self.root = root

    def rpc(self, op: str, *, timeout: float = 35, **fields: object) -> Any:
        result = subprocess.run(self.command, input=json.dumps({'op': op, **fields}),
                                capture_output=True, text=True, timeout=timeout, check=False)
        if result.returncode:
            raise RemoteError(result.stderr.strip() or 'Baidu SDK bridge failed')
        return json.loads(result.stdout)

    def authorize(self) -> None:
        subprocess.run([*self.command, 'authorize'], check=True, timeout=960)

    @contextmanager
    def read(self, fsid: int, size: int) -> Iterator[IO[bytes]]:
        with subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
            assert process.stdin is not None and process.stdout is not None
            try:
                process.stdin.write(json.dumps({'op': 'read', 'ids': [fsid], 'size': size}).encode())
                process.stdin.close()
                yield process.stdout
                if process.wait(timeout=960):
                    raise RemoteError('Baidu readback failed')
            finally:
                if process.poll() is None:
                    process.kill()

    def items(self, path: str) -> Iterator[dict]:
        offset = 0
        while True:
            response = self.rpc('list', path=path, start=offset)
            rows = response.get('list') or []
            yield from rows
            if len(rows) < 100:
                return
            offset += len(rows)

    def find(self, path: str) -> dict | None:
        return next((row for row in self.items(str(PurePosixPath(path).parent))
                     if row['path'] == path), None)

    def mkdir(self, path: str) -> None:
        try:
            self.rpc('mkdir', path=path)
        except RemoteError as exc:
            if str(exc) != 'Baidu errno=-8':
                raise

    def upload(self, local: Path, path: str) -> dict:
        if (existing := self.find(path)) is not None:
            (self.state / f'{sha256(path.encode()).hexdigest()}.upload').unlink(missing_ok=True)
            return existing
        size = local.stat().st_size
        with local.open('rb') as stream:
            blocks = [md5(chunk, usedforsecurity=False).hexdigest()
                      for chunk in iter(lambda: stream.read(PART_BYTES), b'')]
        session = self.state / f'{sha256(path.encode()).hexdigest()}.upload'
        if session.exists():
            pending = json.loads(session.read_text())
        else:
            result = self.rpc('precreate', path=path, size=size, blocks=blocks)
            if result.get('return_type') == 2:
                existing = self.find(path)
                if existing is None:
                    raise RemoteError('Baidu instant upload is not visible yet')
                return existing
            pending = {'id': result['uploadid'], 'parts': result['block_list'] or []}
            atomic_json(session, pending)
        try:
            for part in list(pending['parts']):
                result = self.rpc('slice', path=path, uploadid=pending['id'], part=part, local=str(local),
                                  offset=part * PART_BYTES, size=min(PART_BYTES, size - part * PART_BYTES))
                if result['md5'].lower() != blocks[part]:
                    raise RemoteError('Baidu returned an unexpected part checksum')
                pending['parts'].remove(part)
                atomic_json(session, pending)
            result = self.rpc('create', path=path, size=size, uploadid=pending['id'], blocks=blocks)
        except RemoteError as exc:
            if 'errno=' in str(exc) and str(exc) not in ('Baidu errno=-6', 'Baidu errno=31034'):
                session.unlink(missing_ok=True)
            raise
        session.unlink(missing_ok=True)
        return result

    def verify(self, local: Path, path: str, info: dict, *, readback: bool) -> None:
        size = local.stat().st_size
        if info['path'] != path or info['size'] != size or info['isdir'] or info['fs_id'] <= 0:
            raise RemoteError('Baidu path or size mismatch')
        # Some deployments return an opaque/slice-derived MD5. A cryptographic
        # readback is authoritative when that value cannot be compared.
        server_md5 = info.get('md5', '').lower()
        if readback or not server_md5 or server_md5 != digest(local, 'md5'):
            observed = sha256()
            with self.read(info['fs_id'], size) as stream:
                for block in iter(lambda: stream.read(1024**2), b''):
                    observed.update(block)
            if observed.hexdigest() != digest(local):
                raise RemoteError('Baidu readback checksum mismatch')
