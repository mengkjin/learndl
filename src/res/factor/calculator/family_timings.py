"""Keep recent successful stock factor family timings on the current machine."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from statistics import median
from typing import Literal

from src.proj import Logger, PATH

from .factor_families import FactorFamily

__all__ = ['ExecutionMode', 'FamilyTimings', 'TimingEstimates', 'TimingKey', 'TimingSample']

type ExecutionMode = Literal['serial', 'process', 'thread']
type TimingEstimates = tuple[dict[tuple[str, tuple[str, ...]], float], float]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS family_samples (
    id INTEGER PRIMARY KEY,
    level TEXT NOT NULL,
    mode TEXT NOT NULL,
    family TEXT NOT NULL,
    members TEXT NOT NULL,
    seconds REAL NOT NULL,
    finished_ns INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS family_samples_key
ON family_samples(level, mode, family, members, finished_ns DESC, id DESC);
"""
_REPLAY_SCHEMA = """
CREATE TABLE IF NOT EXISTS replay_samples (
    id INTEGER PRIMARY KEY,
    scope TEXT NOT NULL,
    kind TEXT NOT NULL,
    level TEXT NOT NULL,
    family TEXT NOT NULL,
    members TEXT NOT NULL,
    seconds REAL NOT NULL,
    finished_ns INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS replay_samples_key
ON replay_samples(scope, kind, level, family, members, finished_ns DESC, id DESC);
"""


@dataclass(frozen=True)
class TimingKey:
    level: str
    mode: ExecutionMode
    family: str
    members: tuple[str, ...]

    @classmethod
    def for_family(cls, level: str, mode: ExecutionMode, family: FactorFamily, members: Sequence[str]) -> TimingKey:
        return cls(level, mode, family.fingerprint, tuple(sorted(members)))

    def columns(self) -> tuple[str, str, str, str]:
        return self.level, self.mode, self.family, json.dumps(self.members)


@dataclass(frozen=True)
class TimingSample:
    key: TimingKey
    seconds: float
    finished_ns: int


class FamilyTimings:
    """Load estimates and append one batch of samples without sharing SQLite connections."""

    def __init__(self, path: Path | None = None):
        self.path = path if path is not None else PATH.app_db / 'factor_family_timings.sqlite3'

    @contextmanager
    def _connect(self, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
        address = self.path.resolve().as_uri() + '?mode=ro' if read_only else str(self.path)
        with closing(sqlite3.connect(address, timeout=0.5, uri=read_only)) as db, db:
            yield db

    def estimates(
        self, level: str, mode: ExecutionMode, singleton_fingerprints: set[str],
    ) -> TimingEstimates:
        """Return rolling means and a per-member estimate for an unseen key."""
        estimates: dict[tuple[str, tuple[str, ...]], float] = {}
        try:
            if self.path.exists():
                with self._connect(read_only=True) as db:
                    rows = db.execute(
                        'SELECT family, members, avg(seconds) FROM family_samples '
                        'WHERE level = ? AND mode = ? GROUP BY family, members', (level, mode),
                    )
                    estimates = {(family, tuple(json.loads(members))): seconds for family, members, seconds in rows}
        except (sqlite3.Error, OSError, ValueError) as exc:
            Logger.alert1(f'Unable to load stock factor timings: {exc}')
        singles = [seconds for (family, members), seconds in estimates.items()
                   if len(members) == 1 and family in singleton_fingerprints]
        return estimates, median(singles) if singles else 1.0

    def record(self, samples: Sequence[TimingSample]) -> None:
        if not samples:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as db:
                db.executescript(_SCHEMA)
                db.executemany(
                    'INSERT INTO family_samples(level, mode, family, members, seconds, finished_ns) '
                    'VALUES (?, ?, ?, ?, ?, ?)',
                    [(*sample.key.columns(), sample.seconds, sample.finished_ns) for sample in samples],
                )
                db.executemany(
                    'DELETE FROM family_samples WHERE id IN (SELECT id FROM family_samples '
                    'WHERE level=? AND mode=? AND family=? AND members=? '
                    'ORDER BY finished_ns DESC, id DESC LIMIT -1 OFFSET 5)',
                    sorted({sample.key.columns() for sample in samples}),
                )
        except (sqlite3.Error, OSError) as exc:
            Logger.alert1(f'Unable to save stock factor timings: {exc}')

    def replay_estimates(self, scope: str) -> dict[tuple[str, str, str, tuple[str, ...]], float]:
        """Read stage-specific replay timings without changing the daily samples."""
        try:
            if self.path.exists():
                with self._connect(read_only=True) as db:
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='replay_samples'").fetchone():
                        rows = db.execute(
                            'SELECT kind, level, family, members, avg(seconds) FROM replay_samples '
                            'WHERE scope=? GROUP BY kind, level, family, members', (scope,),
                        )
                        return {(kind, level, family, tuple(json.loads(members))): seconds
                                for kind, level, family, members, seconds in rows}
        except (sqlite3.Error, OSError, ValueError) as exc:
            Logger.alert1(f'Unable to load factor replay timings: {exc}')
        return {}

    def record_replay(self, scope: str, samples: Sequence[tuple[str, TimingSample]]) -> None:
        """Retain five successful samples per stage, profile and measurement key."""
        if not samples:
            return
        keys = [(scope, kind, sample.key.level, sample.key.family, json.dumps(sample.key.members))
                for kind, sample in samples]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._connect() as db:
                db.executescript(_REPLAY_SCHEMA)
                db.executemany(
                    'INSERT INTO replay_samples(scope, kind, level, family, members, seconds, finished_ns) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?)',
                    [(*key, sample.seconds, sample.finished_ns) for key, (_, sample) in zip(keys, samples, strict=True)],
                )
                db.executemany(
                    'DELETE FROM replay_samples WHERE id IN (SELECT id FROM replay_samples '
                    'WHERE scope=? AND kind=? AND level=? AND family=? AND members=? '
                    'ORDER BY finished_ns DESC, id DESC LIMIT -1 OFFSET 5)', sorted(set(keys)),
                )
        except (sqlite3.Error, OSError) as exc:
            Logger.alert1(f'Unable to save factor replay timings: {exc}')
