# coding: utf-8
# description: Rename active database directories and archive retired JS directories.
# content: Move directories on the database filesystem and verify their recorded identities.
# email: False
# mode: os

"""Migrate the local database directory names for v0.7.22."""
from __future__ import annotations

import json
from pathlib import Path
from stat import S_ISDIR
from typing import TypedDict

from src.automation.version_patch import Context
from src.proj.env.path import PATH
from src.proj.log import Logger
from src.shared.file_ops import atomic_json, fsync_dir

__all__ = ['apply', 'verify']

ARCHIVE = '.retired-0.7.22'
INVENTORY = 'database-directories.json'
# This release's on-disk contract must survive future changes to the database registry.
ACTIVE_SOURCES = (
    'trade', 'labels', 'benchmark', 'membership', 'financial', 'holding',
    'analyst', 'index_daily', 'information',
)
JS_SOURCES = ('benchmark_js', 'information_js', 'labels_js', 'trade_js')
LAYOUT = (
    *((f'DB_{source}_ts', f'DB_{source}') for source in ACTIVE_SOURCES),
    *((f'DB_{source}', f'{ARCHIVE}/DB_{source}') for source in JS_SOURCES),
)


class DirectoryMove(TypedDict):
    source: str
    destination: str
    device: int | None
    inode: int | None
    moved: bool


def _database_root(ctx: Context) -> Path:
    return ctx.root / PATH.db.relative_to(PATH.production)


def _identity(path: Path) -> tuple[int, int] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not S_ISDIR(info.st_mode):
        raise ValueError(f'Expected a real directory at {path}')
    return info.st_dev, info.st_ino


def apply(ctx: Context) -> None:
    """Check every pair before writing, then rename any directories still at their old locations."""
    root = _database_root(ctx)
    database = _identity(root)
    archive = _identity(root / ARCHIVE)
    plan: list[DirectoryMove] = []
    for old, new in LAYOUT:
        before = _identity(root / old)
        after = _identity(root / new)
        if before is not None and after is not None:
            raise FileExistsError(f'Both {root / old} and {root / new} exist. Resolve the conflict before retrying.')
        if before is not None and (database is None or before[0] != database[0]
                                   or (archive is not None and new.startswith(f'{ARCHIVE}/')
                                       and before[0] != archive[0])):
            raise ValueError(f'{root / old} cannot be renamed within its database filesystem')
        device, inode = before or after or (None, None)
        plan.append(DirectoryMove(source=old, destination=new, device=device, inode=inode, moved=before is not None))

    atomic_json(ctx.backup_dir / INVENTORY, plan)
    for entry in plan:
        old = root / entry['source']
        new = root / entry['destination']
        if not entry['moved']:
            state = 'already in place' if entry['inode'] is not None else 'absent on this host'
            Logger.stdout(f'{entry["destination"]}: {state}', vb_level=0)
            continue
        new.parent.mkdir(exist_ok=True)
        if _identity(new) is not None:
            raise FileExistsError(new)
        old.rename(new)
        fsync_dir(new.parent)
        if new.parent != root:
            fsync_dir(root)
        Logger.stdout(f'{old} → {new}', vb_level=0)


def verify(ctx: Context) -> bool:
    """Verify each active name and archive entry against the pre-move directory identity."""
    root = _database_root(ctx)
    _identity(root)
    _identity(root / ARCHIVE)
    plan: list[DirectoryMove] = json.loads((ctx.backup_dir / INVENTORY).read_text())
    if tuple((entry['source'], entry['destination']) for entry in plan) != LAYOUT:
        return False
    for entry in plan:
        if _identity(root / entry['source']) is not None:
            return False
        expected = None if entry['inode'] is None else (entry['device'], entry['inode'])
        if _identity(root / entry['destination']) != expected:
            return False
    return True
