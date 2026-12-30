"""Copy unchanged byte ranges from a verified base and transmit literals for new content."""
from __future__ import annotations

import mmap
import re
import struct
from collections.abc import Iterator
from pathlib import Path

__all__ = ['encode_delta', 'restore_delta']

# Content-defined boundaries survive moves, inserted rows and changed archive headers.
_ANCHOR = re.compile(rb'[\x1b\x5a\x8b\xe1][\x2c\x4f\xa1\xd2]')
_MAGIC = b'LDDELTA1'
_RECORD = struct.Struct('>II')
_LITERAL = 0xffffffff
_LIMIT = 512 * 1024**2
_MIN_BLOCK = 512
_MAX_BLOCK = 64 * 1024


def _blocks(data: mmap.mmap) -> Iterator[tuple[int, bytes]]:
    start = 0
    while start < len(data):
        stop = min(start + _MAX_BLOCK, len(data))
        anchor = _ANCHOR.search(data, start + _MIN_BLOCK, stop)
        if anchor:
            stop = anchor.end()
        yield start, data[start:stop]
        start = stop


def encode_delta(base: Path, source: Path, patch: Path) -> bool:
    """Encode immutable inputs. Keep a full transfer when the patch is not economical."""
    size = source.stat().st_size
    if not all(_MAX_BLOCK <= n <= _LIMIT for n in (size, base.stat().st_size)):
        return False
    with (
        base.open('rb') as first, source.open('rb') as second,
        mmap.mmap(first.fileno(), 0, access=mmap.ACCESS_READ) as old,
        mmap.mmap(second.fileno(), 0, access=mmap.ACCESS_READ) as new,
        patch.open('xb') as out,
    ):
        # Only retain offsets; verify the exact bytes after looking up each block.
        offsets = {hash(block): pos for pos, block in _blocks(old)}
        out.write(_MAGIC)
        for _, block in _blocks(new):
            pos = offsets.get(hash(block))
            if pos is not None and old[pos:pos + len(block)] == block:
                out.write(_RECORD.pack(pos, len(block)))
            else:
                out.write(_RECORD.pack(_LITERAL, len(block)))
                out.write(block)
            if out.tell() >= size * 0.9:
                break
        else:
            return True
    patch.unlink()
    return False


def restore_delta(base: Path, patch: Path, destination: Path, size: int) -> None:
    """Expand bounded records into a private file. Callers verify base, patch and output digests."""
    if not 0 < size <= _LIMIT:
        raise ValueError('Invalid delta result size')
    with base.open('rb') as old, patch.open('rb') as src, destination.open('xb') as out:
        if src.read(len(_MAGIC)) != _MAGIC:
            raise ValueError('Invalid delta format')
        remaining = size
        while remaining:
            header = src.read(_RECORD.size)
            if len(header) != _RECORD.size:
                raise ValueError('Truncated delta record')
            pos, length = _RECORD.unpack(header)
            if length > min(remaining, _MAX_BLOCK) or length < min(_MIN_BLOCK, remaining):
                raise ValueError('Invalid delta block size')
            if pos == _LITERAL:
                block = src.read(length)
            else:
                old.seek(pos)
                block = old.read(length)
            if len(block) != length:
                raise ValueError('Truncated source block')
            out.write(block)
            remaining -= length
        if src.read(1):
            raise ValueError('Unexpected trailing delta data')
