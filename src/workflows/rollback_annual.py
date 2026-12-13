"""Publish annual portfolio inputs while retaining the recoverable generation."""
from __future__ import annotations

import fcntl
from hashlib import sha256

import pandas as pd

from src.automation.scheduling.rollback_control import RollbackWindow
from src.data import DATAVENDOR
from src.data.util.prices.adjusted import atomic_frame
from src.proj import CALENDAR
from src.res.factor.fmp import annual_inputs as annual
from src.shared.file_ops import atomic_bytes, atomic_json

from .rollback_transaction import RollbackStage

__all__ = ['annual_portfolio_stage']


def annual_portfolio_stage(window: RollbackWindow, revision: str) -> RollbackStage | None:
    """Refresh returns from the trusted close and membership from the next session."""
    projected = {int(date) for date in CALENDAR.range(window.source_start, window.cutoff, 'td', until_today=False)}
    all_dates = sorted(date for date in set(annual.available_dates()) | projected if date >= annual.FIRST_DATE)
    if not all_dates:
        return None
    years: dict[str, list[int]] = {}
    for date in all_dates:
        years.setdefault(str(date // 10000), []).append(date)
    root = annual._root()
    digest = sha256(f'{window.trusted}:{window.cutoff}:{revision}'.encode()).hexdigest()
    generation = root / f'generation-rollback-{digest[:32]}'
    manifest = {'schema': annual.SCHEMA, 'years': years}
    outputs = tuple(generation / f'{year}-{kind}.feather' for year in years for kind in annual.KINDS)

    def write() -> None:
        DATAVENDOR.clear_all()
        root.mkdir(parents=True, exist_ok=True)
        with (root / 'writer.lock').open('a') as writer, (root / 'publish.lock').open('a') as publication:
            fcntl.flock(writer, fcntl.LOCK_EX)
            try:
                previous, _ = annual._current(root)
            except FileNotFoundError:
                if (root / 'current').exists():
                    raise
                previous = None
            for year, dates in years.items():
                for kind, build in (('market', annual._market), ('membership', annual._membership)):
                    first = window.trusted if kind == 'market' else window.source_start
                    affected = {date for date in dates if first <= date <= window.cutoff}
                    old_path = None if previous is None else previous / f'{year}-{kind}.feather'
                    if old_path is not None and old_path.is_file():
                        prior = pd.read_feather(old_path)
                        keep = prior.loc[~prior['date'].isin(affected)]
                        unpublished = set(dates).difference(prior['date']) if kind == 'market' else set()
                        target = sorted(affected | unpublished)
                        frame = pd.concat([keep, build(target)], ignore_index=True) if target else keep
                    else:
                        frame = build(dates)
                    if kind == 'market':
                        frame['industry'] = frame['industry'].astype('category')
                    frame = frame.sort_values(['date', 'secid'], ignore_index=True)
                    annual._validate(kind, frame, dates)
                    atomic_frame(frame, generation / f'{year}-{kind}.feather')
            atomic_json(generation / 'manifest.json', manifest)
            fcntl.flock(publication, fcntl.LOCK_EX)
            atomic_bytes(root / 'current', generation.name.encode())

    def verify() -> None:
        current, installed = annual._current(root)
        if current != generation or installed != manifest:
            raise ValueError('The rebuilt annual portfolio generation is not current')
        for year, dates in years.items():
            for kind, build in (('market', annual._market), ('membership', annual._membership)):
                first = window.trusted if kind == 'market' else window.source_start
                targets = [date for date in dates if first <= date <= window.cutoff]
                frame = pd.read_feather(generation / f'{year}-{kind}.feather')
                annual._validate(kind, frame, dates)
                if targets:
                    rows = frame.loc[frame['date'].isin(targets)].reset_index(drop=True)
                    expected = build(targets).sort_values(['date', 'secid'], ignore_index=True)
                    if not rows.empty or not expected.empty:
                        pd.testing.assert_frame_equal(rows, expected, check_dtype=False, check_categorical=False)

    return RollbackStage('annual-portfolio', (*outputs, generation / 'manifest.json', root / 'current'),
                         write, verify, input_fingerprint=digest)
