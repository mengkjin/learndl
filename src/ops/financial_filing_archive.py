"""Relocate the old content-addressed filing backups out of the live database."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import os
from pathlib import Path
import re
from shutil import copy2
from stat import S_ISREG
from tempfile import mkstemp

from src.proj import DB, Logger, PATH
from src.proj.db.io.output_lock import output_lock
from src.shared.file_ops import fsync_dir, real_tree
from src.shared.partition_dates import partition_date

__all__ = ['main']

_LAYOUT = '*/*/.filing_history/*/*.feather'


def _digest(path: Path) -> str:
    if not S_ISREG(path.lstat().st_mode):
        raise ValueError(f'Filing backup must be a regular file: {path}')
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _inventory(financial: Path, destination: Path) -> list[tuple[Path, Path]]:
    copies = []
    for source in sorted(financial.glob(_LAYOUT)):
        table, year, _, partition, name = source.relative_to(financial).parts
        period = partition_date(partition, prefix=f'{table}.', suffix='')
        if table.startswith('.') or period is None or year != f'{period.year:04d}':
            continue
        if not re.fullmatch(r'[0-9a-f]{64}\.feather', name):
            continue
        source = real_tree(source)
        target = real_tree(destination / source.relative_to(financial))
        if _digest(source) != source.stem:
            raise ValueError(f'Filing backup digest differs from its filename: {source}')
        if target.exists() and _digest(target) != source.stem:
            raise ValueError(f'Filing archive destination has different bytes: {target}')
        copies.append((source, target))
    return copies


def _publish(source: Path, target: Path, expected: str) -> None:
    """Copy on the archive filesystem before publishing without replacement."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = mkstemp(prefix=f'.{target.name}-', dir=target.parent)
    os.close(fd)
    staged = Path(name)
    try:
        copy2(source, staged)
        if _digest(staged) != expected:
            raise ValueError(f'Filing backup changed during relocation: {source}')
        with staged.open('rb') as stream:
            os.fsync(stream.fileno())
        os.link(staged, target)
    finally:
        staged.unlink(missing_ok=True)


def _relocate(financial: Path, destination: Path, *, apply: bool = False) -> list[tuple[Path, Path]]:
    financial, destination = real_tree(financial), real_tree(destination)
    if destination.is_relative_to(financial) or financial.is_relative_to(destination):
        raise ValueError('Filing archive and live data directories must be separate')
    if not financial.is_dir():
        raise FileNotFoundError(f'Live financial database directory not found: {financial}')
    if not apply:
        return _inventory(financial, destination)
    if not any(financial.glob(_LAYOUT)):
        return []

    with output_lock(destination):
        copies = _inventory(financial, destination)
        for source, target in copies:
            expected = source.stem
            if not target.exists():
                _publish(source, target, expected)
            if _digest(real_tree(target)) != expected or _digest(real_tree(source)) != expected:
                raise ValueError(f'Filing backup could not be verified before removing its old link: {source}')
            fsync_dir(target.parent)
            source.unlink()
            fsync_dir(source.parent)
        return copies


def main() -> None:
    """Show the planned relocation, or apply it to the configured live financial database."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Relocate verified backups; the default is a dry run')
    args = parser.parse_args()
    financial = DB.DBPath.Parent('financial')
    destination = PATH.lc_machine / 'financial_disclosures' / 'legacy_filing_history'
    copies = _relocate(financial, destination, apply=args.apply)
    for source, target in copies:
        Logger.stdout(f'{source} -> {target}', vb_level=0)
    action = 'Relocated' if args.apply else 'Eligible for relocation'
    Logger.stdout(f'{action}: {len(copies)} verified filing backup(s)', vb_level=0)


if __name__ == '__main__':
    main()
