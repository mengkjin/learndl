"""Integrate GPU observations and retain revisioned summaries in a private SQLite ledger."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sqlite3
from typing import Literal, TypedDict

from src.shared.file_ops import real_tree

__all__ = ['DAY', 'HOUR', 'Observation', 'Ledger', 'Window', 'day_start', 'integrate', 'decode_window']

HOUR = 3600
DAY = 24 * HOUR
_SHANGHAI = 8 * HOUR
_MAX_INTERVAL = 60
_LOW_TIME = 300
_KEEP = 90 * DAY
_STATES = ('single', 'shared', 'idle', 'unknown', 'missing')
_REASONS = {'driver_missing', 'driver_timeout', 'driver_error', 'permission_denied', 'device_missing', 'metrics_unavailable',
            'processes_unavailable', 'unverified_process', 'no_observation', 'restart', 'clock_change'}
_UUID = re.compile(r'GPU-[a-fA-F0-9-]{1,60}')
_RUN = re.compile(r'[0-9a-f]{32}')
_State = Literal['single', 'shared', 'idle', 'unknown']


class Window(TypedDict):
    uuid: str
    index: int
    start: int
    end: int
    revision: int
    seconds: dict[str, int]
    reasons: dict[str, int]
    run_seconds: dict[str, int]
    stage_seconds: dict[str, int]
    utilization_seconds: float
    peak_mib: float | None
    low_seconds: int
    investigate_seconds: int


@dataclass(frozen=True)
class Observation:
    at: int
    monotonic: float
    boot: str
    uuid: str
    index: int
    utilization: float | None
    used_mib: float | None
    state: _State
    runs: tuple[str, ...] = ()
    reason: str = ''
    stage: str = ''
    eligible: bool = False
    total_mib: float | None = None
    watts: float | None = None
    temperature: float | None = None


def day_start(at: int) -> int:
    """Return the beginning of the local operating day in UTC epoch seconds."""
    return (at + _SHANGHAI) // DAY * DAY - _SHANGHAI


def _spans(rows: list[Observation]) -> Iterator[tuple[int, int, Observation, str]]:
    for previous, current in zip(rows, rows[1:]):
        if current.at <= previous.at:
            continue
        if current.boot != previous.boot:
            yield previous.at, current.at, previous, 'restart'
            continue
        delta = current.monotonic - previous.monotonic
        elapsed = current.at - previous.at
        if delta <= 0 or abs(elapsed - delta) > 5:
            yield previous.at, current.at, previous, 'clock_change'
            continue
        stop = min(current.at, previous.at + _MAX_INTERVAL)
        yield previous.at, stop, previous, ''
        if stop < current.at:
            yield stop, current.at, previous, 'no_observation'


def integrate(rows: list[Observation], start: int, end: int) -> Window:
    """Use the preceding observation, without extrapolating from the final sample."""
    if not rows or start >= end:
        raise ValueError('A device and increasing window are required')
    seconds: Counter[str] = Counter(dict.fromkeys(_STATES, 0))
    reasons: Counter[str] = Counter()
    runs: Counter[str] = Counter()
    stages: Counter[str] = Counter()
    peak = None
    utilization = 0.0
    low = investigate = low_run = low_clip = eligible_clip = 0
    for left, right, draw, gap in _spans(rows):
        overlap = max(0, min(end, right) - max(start, left))
        if draw.utilization is None or gap:
            if overlap:
                reasons[gap or draw.reason or 'metrics_unavailable'] += overlap
            low_run = low_clip = eligible_clip = 0
            continue
        if overlap:
            seconds[draw.state] += overlap
            utilization += draw.utilization * overlap
            if draw.used_mib is not None:
                peak = draw.used_mib if peak is None else max(peak, draw.used_mib)
            if draw.reason:
                reasons[draw.reason] += overlap
            for run in draw.runs:
                runs[run] += overlap
            if draw.stage:
                stages[draw.stage] += overlap
        if draw.utilization >= 10:
            low_run = low_clip = eligible_clip = 0
        elif low_run < _LOW_TIME:
            low_run += right - left
            low_clip += overlap
            eligible_clip += overlap if draw.eligible else 0
            if low_run >= _LOW_TIME:
                low += low_clip
                investigate += eligible_clip
        else:
            low += overlap
            investigate += overlap if draw.eligible else 0
    missing = end - start - sum(seconds.values())
    explained = sum(count for reason, count in reasons.items()
                    if reason not in ('processes_unavailable', 'unverified_process'))
    if missing > explained:
        reasons['no_observation'] += missing - explained
    seconds['missing'] = missing
    latest = next((draw for draw in reversed(rows) if draw.at < end), rows[0])
    return {'uuid': latest.uuid, 'index': latest.index, 'start': start, 'end': end, 'revision': 1,
            'seconds': dict(seconds), 'reasons': dict(reasons), 'run_seconds': dict(runs),
            'stage_seconds': dict(stages), 'utilization_seconds': utilization, 'peak_mib': peak,
            'low_seconds': low, 'investigate_seconds': investigate}


def decode_window(value: object) -> Window | None:
    """Validate a complete published hour or day and ignore all unrecognized fields."""
    if not isinstance(value, dict):
        return None
    uuid, start, end, index, revision = (value.get(key) for key in ('uuid', 'start', 'end', 'index', 'revision'))
    if (not isinstance(uuid, str) or not _UUID.fullmatch(uuid) or type(start) is not int or type(end) is not int
            or start < 0 or start % HOUR or end - start not in (HOUR, DAY)
            or end - start == DAY and day_start(start) != start
            or type(index) is not int or not 0 <= index < 1024 or type(revision) is not int or revision < 1):
        return None
    span = end - start

    def counts(key: str, keys) -> dict[str, int] | None:
        raw = value.get(key)
        if not isinstance(raw, dict) or len(raw) > 512:
            return None
        if any(not isinstance(k, str) or not keys(k) or type(v) is not int or not 0 <= v <= span
               for k, v in raw.items()):
            return None
        return dict(raw)

    seconds = counts('seconds', _STATES.__contains__)
    reasons = counts('reasons', _REASONS.__contains__)
    runs = counts('run_seconds', _RUN.fullmatch)
    stages = counts('stage_seconds', {'load', 'fit', 'evaluate', 'save'}.__contains__)
    if (seconds is None or reasons is None or runs is None or stages is None
            or set(seconds) != set(_STATES) or sum(seconds.values()) != span):
        return None
    covered = span - seconds['missing']
    low, investigate, utilization, peak = (value.get(key) for key in
        ('low_seconds', 'investigate_seconds', 'utilization_seconds', 'peak_mib'))
    if (type(low) is not int or type(investigate) is not int or not 0 <= investigate <= low <= covered
            or isinstance(utilization, bool) or not isinstance(utilization, (int, float))
            or not 0 <= utilization <= 100 * covered
            or peak is not None and (isinstance(peak, bool) or not isinstance(peak, (int, float))
                                     or not 0 <= peak <= 1e8)):
        return None
    return {'uuid': uuid, 'index': index, 'start': start, 'end': end, 'revision': revision, 'seconds': seconds,
            'reasons': reasons, 'run_seconds': runs, 'stage_seconds': stages, 'utilization_seconds': float(utilization),
            'peak_mib': peak, 'low_seconds': low, 'investigate_seconds': investigate}


def _daily(items: list[Window], start: int) -> Window:
    last = items[-1]
    seconds: Counter[str] = Counter(dict.fromkeys(_STATES, 0))
    reasons: Counter[str] = Counter()
    runs: Counter[str] = Counter()
    stages: Counter[str] = Counter()
    for hour in items:
        seconds.update(hour['seconds'])
        reasons.update(hour['reasons'])
        runs.update(hour['run_seconds'])
        stages.update(hour['stage_seconds'])
    absent = DAY - sum(seconds.values())
    seconds['missing'] += absent
    if absent:
        reasons['no_observation'] += absent
    return {'uuid': last['uuid'], 'index': last['index'], 'start': start, 'end': start + DAY,
            'revision': sum(hour['revision'] for hour in items), 'seconds': dict(seconds), 'reasons': dict(reasons),
            'run_seconds': dict(runs), 'stage_seconds': dict(stages),
            'utilization_seconds': sum(hour['utilization_seconds'] for hour in items),
            'low_seconds': sum(hour['low_seconds'] for hour in items),
            'investigate_seconds': sum(hour['investigate_seconds'] for hour in items),
            'peak_mib': max((hour['peak_mib'] for hour in items if hour['peak_mib'] is not None), default=None)}


class Ledger:
    """One host's private observations and independently mergeable sealed summaries."""

    def __init__(self, path: Path, *, source_host: str | None = None):
        self.path = real_tree(path)
        self.source_host = source_host

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=0.05)
        try:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS draws (
                    uuid TEXT NOT NULL, at INTEGER NOT NULL, body TEXT NOT NULL, PRIMARY KEY(uuid, at));
                CREATE INDEX IF NOT EXISTS draws_time ON draws(at);
                CREATE TABLE IF NOT EXISTS latest (uuid TEXT PRIMARY KEY, at INTEGER NOT NULL, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS windows (
                    uuid TEXT NOT NULL, start INTEGER NOT NULL, span INTEGER NOT NULL,
                    revision INTEGER NOT NULL, body TEXT NOT NULL, PRIMARY KEY(uuid, start, span));
                CREATE INDEX IF NOT EXISTS window_time ON windows(span, start);
                CREATE TABLE IF NOT EXISTS cursor (name TEXT PRIMARY KEY, end INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS publish_days (day INTEGER PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)
            if self.source_host is not None:
                with db:
                    db.execute("INSERT OR IGNORE INTO metadata VALUES ('source_host',?)", (self.source_host,))
                    self._check_source(db)
        except (sqlite3.Error, ValueError):
            db.close()
            raise
        return db

    def _check_source(self, db: sqlite3.Connection) -> None:
        if self.source_host is not None:
            saved = db.execute("SELECT value FROM metadata WHERE key='source_host'").fetchone()
            if saved != (self.source_host,):
                raise ValueError('GPU ledger belongs to a different source host')

    @staticmethod
    def _draws(db: sqlite3.Connection, sql: str, args: tuple = ()) -> list[Observation]:
        return [Observation(**json.loads(body)) for (body,) in db.execute(sql, args)]

    def record(self, observations: Iterable[Observation], *, at: int, monotonic: float, boot: str,
               absent_reason: str = 'device_missing') -> None:
        """Record an atomic batch, including unavailable metrics for known devices."""
        with closing(self._connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            incoming = {draw.uuid: draw for draw in observations if _UUID.fullmatch(draw.uuid)}
            if any((draw.at, draw.monotonic, draw.boot) != (at, monotonic, boot) for draw in incoming.values()):
                raise ValueError('GPU observations must describe one sampling instant')
            previous = self._draws(db, 'SELECT body FROM latest')
            for old in previous:
                if old.uuid not in incoming:
                    incoming[old.uuid] = Observation(at, monotonic, boot, old.uuid, old.index, None, None,
                                              'unknown', reason=absent_reason)
            for draw in incoming.values():
                body = json.dumps(asdict(draw), allow_nan=False)
                changed = db.execute('''INSERT INTO latest VALUES (?,?,?)
                    ON CONFLICT(uuid) DO UPDATE SET at=excluded.at, body=excluded.body
                    WHERE latest.at < excluded.at''', (draw.uuid, draw.at, body)).rowcount
                if changed:
                    db.execute('INSERT INTO draws VALUES (?,?,?)', (draw.uuid, draw.at, body))
            self._seal(db, at)
            sealed = db.execute("SELECT end FROM cursor WHERE name='sealed'").fetchone()
            if sealed:
                db.execute("""DELETE FROM draws WHERE rowid IN
                           (SELECT rowid FROM draws WHERE at < ? ORDER BY at LIMIT 512)""",
                           (min(at - _KEEP, sealed[0] - HOUR),))

    @staticmethod
    def _save(db: sqlite3.Connection, window: Window) -> bool:
        span = window['end'] - window['start']
        stored = db.execute('''INSERT INTO windows VALUES (?,?,?,?,?)
            ON CONFLICT(uuid,start,span) DO UPDATE SET revision=excluded.revision, body=excluded.body
            WHERE windows.revision < excluded.revision''',
            (window['uuid'], window['start'], span, window['revision'], json.dumps(window, allow_nan=False))).rowcount
        if stored:
            db.execute('INSERT OR IGNORE INTO publish_days VALUES (?)', (day_start(window['start']),))
        return bool(stored)

    def _rollup(self, db: sqlite3.Connection, day: int) -> None:
        rows = db.execute('SELECT body FROM windows WHERE span=? AND start>=? AND start<? ORDER BY start',
                          (HOUR, day, day + DAY))
        groups: defaultdict[str, list[Window]] = defaultdict(list)
        for (body,) in rows:
            window = decode_window(json.loads(body))
            if window is not None:
                groups[window['uuid']].append(window)
        for items in groups.values():
            self._save(db, _daily(items, day))

    def _seal(self, db: sqlite3.Connection, now: int) -> None:
        end = (now - _LOW_TIME - _MAX_INTERVAL) // HOUR * HOUR
        cursor = db.execute("SELECT end FROM cursor WHERE name='sealed'").fetchone()
        first = db.execute('SELECT min(at) FROM draws').fetchone()[0]
        if first is None:
            return
        start = cursor[0] if cursor else first // HOUR * HOUR
        if start >= end:
            return
        # Backfill in bounded transactions after an extended outage.
        end = min(end, start + 24 * HOUR)
        rows = self._draws(db, '''SELECT body FROM draws WHERE at BETWEEN ? AND ?
            UNION ALL SELECT draws.body FROM draws JOIN
                (SELECT uuid,min(at) AS at FROM draws WHERE at>? GROUP BY uuid) future
                USING (uuid,at)''',
                           (start - _LOW_TIME - _MAX_INTERVAL, end + _LOW_TIME + _MAX_INTERVAL,
                            end + _LOW_TIME + _MAX_INTERVAL))
        cards: defaultdict[str, list[Observation]] = defaultdict(list)
        for row in sorted(rows, key=lambda row: row.at):
            cards[row.uuid].append(row)
        touched_days = set()
        for hour in range(start, end, HOUR):
            edge = hour + HOUR + _LOW_TIME + _MAX_INTERVAL
            for samples in cards.values():
                nearby = [row for row in samples if hour - _LOW_TIME - _MAX_INTERVAL <= row.at <= edge]
                if not any(hour - _MAX_INTERVAL < row.at < hour + HOUR + _MAX_INTERVAL for row in nearby):
                    continue
                following = next((row for row in samples if row.at > edge), None)
                if following is not None:
                    nearby.append(following)
                self._save(db, integrate(nearby, hour, hour + HOUR))
                touched_days.add(day_start(hour))
        if start > day_start(start):
            touched_days.add(day_start(start))
        for day in sorted(touched_days):
            if day + DAY <= end:
                self._rollup(db, day)
        db.execute("INSERT OR REPLACE INTO cursor VALUES ('sealed',?)", (end,))

    def pending_days(self) -> list[int]:
        with closing(self._connect()) as db:
            return [day for (day,) in db.execute('SELECT day FROM publish_days ORDER BY day LIMIT 4')]

    @staticmethod
    def _windows(db: sqlite3.Connection, start: int, end: int) -> list[Window]:
        rows = db.execute('SELECT body FROM windows WHERE start>=? AND start+span<=? ORDER BY start,span,uuid',
                          (start, end))
        return [window for (body,) in rows if (window := decode_window(json.loads(body))) is not None]

    def windows(self, start: int, end: int) -> list[Window]:
        """Export sealed state only, suitable for publication or an offline restore."""
        if not self.path.is_file():
            return []
        with closing(sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True, timeout=0.05)) as db:
            self._check_source(db)
            return self._windows(db, start, end)

    def mark_published(self, day: int, published: list[Window]) -> None:
        with closing(self._connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            if self._windows(db, day, day + DAY) == published:
                db.execute('DELETE FROM publish_days WHERE day=?', (day,))

    def restore(self, windows: Iterable[Window]) -> int:
        """Merge higher revisions by device and window without adding duplicate time."""
        with closing(self._connect()) as db, db:
            db.execute('BEGIN IMMEDIATE')
            return sum(self._save(db, checked) for item in windows if (checked := decode_window(item)) is not None)

    def recent(self, now: int) -> tuple[list[Window], list[dict[str, object]]]:
        """Return trailing closed-by-observation hours and a short utilization trace."""
        with closing(self._connect()) as db:
            cursor = db.execute("SELECT end FROM cursor WHERE name='sealed'").fetchone()
            start = max(now // HOUR * HOUR - HOUR, cursor[0] if cursor else 0)
            rows = self._draws(db, 'SELECT body FROM draws WHERE at BETWEEN ? AND ? ORDER BY at',
                               (start - _LOW_TIME - _MAX_INTERVAL, now))
        cards: defaultdict[str, list[Observation]] = defaultdict(list)
        trace = []
        for draw in rows:
            cards[draw.uuid].append(draw)
            if now - 900 <= draw.at <= now:
                trace.append({'uuid': draw.uuid, 'at': draw.at, 'utilization': draw.utilization, 'used_mib': draw.used_mib})
        return ([integrate(samples, hour, hour + HOUR) for samples in cards.values()
                 for hour in range(start, now // HOUR * HOUR + HOUR, HOUR)], trace)
