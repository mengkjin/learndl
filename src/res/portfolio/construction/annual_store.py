"""On-disk schema, pointer and locking shared by annual portfolio readers and writers."""
from __future__ import annotations

import fcntl
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

import pandas as pd

from src.proj import PATH

__all__ = [
    'SCHEMA', 'FIRST_DATE', 'PRICES', 'COLUMNS', 'KINDS', 'Manifest',
    'cache_root', 'current', 'snapshot', 'writer', 'validate',
]

SCHEMA = 1
FIRST_DATE = 20170103
PRICES = ('close', 'open', 'vwap')
COLUMNS = {'market': {'date', 'secid', 'industry', *(f'return_{price}' for price in PRICES)},
           'membership': {'date', 'secid'}}
KINDS = ('market', 'membership')


class Manifest(TypedDict):
    schema: int
    years: dict[str, list[int]]


def cache_root() -> Path:
    return PATH.interim / 'annual_portfolio_inputs'


def current(root: Path) -> tuple[Path, Manifest]:
    """Read the active generation. Hold snapshot or writer while using its files."""
    generation = (root / 'current').read_text().strip()
    if not generation.startswith('generation-') or Path(generation).name != generation:
        raise ValueError('Invalid annual portfolio input pointer')
    folder = root / generation
    manifest = json.loads((folder / 'manifest.json').read_text())
    if not isinstance(manifest, dict) or manifest.get('schema') != SCHEMA or not isinstance(manifest.get('years'), dict):
        raise ValueError('Unsupported annual portfolio input format')
    return folder, {'schema': SCHEMA, 'years': manifest['years']}


@contextmanager
def snapshot(root: Path) -> Iterator[tuple[Path, Manifest]]:
    """Pin the active generation until the reader has opened all required files."""
    with (root / 'publish.lock').open('rb') as publication:
        fcntl.flock(publication, fcntl.LOCK_SH)
        yield current(root)


@contextmanager
def writer(root: Path) -> Iterator[Callable[[], None]]:
    """Serialize writers. Call the yielded lock before rechecking or switching the pointer.

    Readers may open the previous generation throughout the build. Once acquired,
    the publication lock stays exclusive through cleanup until this context exits.
    """
    with (root / 'writer.lock').open('a') as writer_lock, (root / 'publish.lock').open('a') as publication:
        fcntl.flock(writer_lock, fcntl.LOCK_EX)

        def lock_publication() -> None:
            fcntl.flock(publication, fcntl.LOCK_EX)

        yield lock_publication


def validate(kind: str, frame: pd.DataFrame, dates: list[int]) -> None:
    if (not COLUMNS[kind].issubset(frame.columns)
            or frame[['date', 'secid']].isna().any().any()
            or not frame.date.is_monotonic_increasing
            or frame.duplicated(['date', 'secid']).any()
            or not set(frame.date.unique()).issubset(dates)):
        raise ValueError(f'Invalid annual portfolio {kind} data for {dates[0] // 10000}')
    if kind == 'market' and set(frame.date.unique()) != set(dates):
        raise ValueError(f'Missing trading dates in annual market data for {dates[0] // 10000}')
