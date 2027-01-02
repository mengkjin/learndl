"""Daily raw Qlib Alpha158 panels and bounded, resumable calendar-year backfills."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import batched, groupby
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch

from src.data.preprocess.alpha158 import ALPHA158_START_DATE, read_alpha158_day
from src.data.preprocess.processors.trade import PrePro_dayohlcv
from src.data.util import DataBlock
from src.proj import Base, CALENDAR, DB, Logger, MACHINE
from src.proj.db.io.output_lock import output_lock
from src.shared.numeric.qlib import ALPHA158, alpha158

from src.data.update.basic import BasicCustomUpdater

__all__ = ['Alpha158Updater']

_LOOKBACK = 60
_FIELDS = ('adjfactor', *PrePro_dayohlcv.columns)


def _stamp(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _load_bars(dates: Sequence[int], *, observe_day: Callable[[int], None] | None = None) -> DataBlock:
    """Bypass raw dumps so rollback and historical corrections read the current daily files."""
    raw = DB.loads_pl('trade', 'day', dates=list(dates), use_alt=True, vb_level='never')
    if raw.is_empty() or not {'date', 'secid', *_FIELDS}.issubset(raw.columns):
        raise FileNotFoundError(f'Incomplete trade/day schema for Alpha158 {dates[0]}..{dates[-1]}')
    block = DataBlock.from_polars(raw.select('secid', 'date', *_FIELDS))
    if not np.array_equal(block.date, dates):
        raise FileNotFoundError(f'Missing trade/day for Alpha158: {np.setdiff1d(dates, block.date)[:5]}')
    processor = PrePro_dayohlcv('fit', vb_level='never')
    processor.observe_factor_day = observe_day
    bars = processor.process_blocks({'day': block})
    # A relaxed union of daily files can hide a day missing an entire input field.
    empty = ~torch.isfinite(bars.values).all(-1).any(dim=(0, 2))
    if empty.any():
        raise FileNotFoundError(f'No valid trade/day bars for Alpha158: {bars.date[empty.numpy()][:5]}')
    return bars.mask_values(mask=processor.mask)


class Alpha158Updater(BasicCustomUpdater):
    """Persist one unscaled float32 cross section per trading day."""

    START_DATE = ALPHA158_START_DATE
    DB_SRC = 'exposure'
    DB_KEY = 'alpha158'
    ACCEPTABLE_UPDATE_TYPES = (Base.UpdateType.UPDATE, Base.UpdateType.ROLLBACK, Base.UpdateType.RECALC)

    @staticmethod
    def available_end() -> int:
        return min(CALENDAR.update_to(), CALENDAR.updated(), CALENDAR.calendar_end())

    @classmethod
    def proceed_update(
        cls, start: int | None = None, end: int | None = None, overwrite: bool = False, **kwargs,
    ) -> Base.UpdateFlag:
        """Bootstrap only the current close. The maintenance job owns the initial history."""
        first = max(start or cls.START_DATE, cls.START_DATE)
        available = cls.available_end()
        last = min(end or available, available)
        if first > last:
            return Base.UpdateFlag.SKIPPED
        if not overwrite:
            # Bound routine hole repair even during a partial multi-year backfill.
            earliest = DB.min_date(cls.DB_SRC, cls.DB_KEY)
            first = max(first, CALENDAR.td(last, -19).as_int(),
                        earliest if earliest <= last else CALENDAR.td(last).as_int())
        if first > last:
            return Base.UpdateFlag.SKIPPED
        dates = [int(d) for d in CALENDAR.range(first, last) if overwrite or not cls._complete(int(d))]
        if not dates:
            return Base.UpdateFlag.SKIPPED
        for _ in cls.iter_backfill(dates, overwrite=overwrite):
            pass
        return Base.UpdateFlag.SUCCESS

    @classmethod
    def _complete(cls, date: int) -> bool:
        if not DB.path(cls.DB_SRC, cls.DB_KEY, date).is_file():
            return False
        try:
            read_alpha158_day(date)
        except (ValueError, FileNotFoundError):
            return False
        return True

    @staticmethod
    @torch.inference_mode()
    def _calculate_batch(bars: DataBlock, dates: tuple[int, ...]) -> Iterator[tuple[int, int, pd.DataFrame]]:
        """Pack valid (day, stock) windows, keeping each day's own universe and denominator."""
        indices = np.searchsorted(bars.date, dates)
        if indices[-1] >= len(bars.date) or not np.array_equal(bars.date[indices], dates) or indices[0] < _LOOKBACK:
            raise ValueError(f'Invalid Alpha158 trading dates or warmup: {dates}')
        # The strided view is free. Materialize at most batch_days of valid windows.
        windows = bars.values.squeeze(2).unfold(1, _LOOKBACK + 1, 1).permute(1, 0, 3, 2)
        subset = windows[indices - _LOOKBACK]
        valid = torch.isfinite(subset).all(dim=(2, 3))
        counts = valid.sum(1).tolist()
        if 0 in counts:
            raise ValueError(f'No complete Alpha158 windows at {dates[counts.index(0)]}')
        panel = alpha158(subset[valid]).squeeze(1)
        if torch.isinf(panel).any():
            raise ValueError(f'Infinite Alpha158 value in {dates}')
        for date, index, mask, values in zip(dates, indices, valid, panel.split(counts), strict=True):
            frame = pd.DataFrame(values.numpy(), columns=ALPHA158)
            frame.insert(0, 'secid', bars.secid[mask.numpy()].astype(np.int64, copy=False))
            yield date, int(index), frame

    @classmethod
    def calculate_replay(cls, dates: Sequence[int]) -> Iterator[tuple[int, pd.DataFrame]]:
        """Return bounded batches to the isolated replay's journaled publisher."""
        for _, group in groupby(dates, key=lambda d: d // 100):
            targets = list(group)
            first = CALENDAR.td(targets[0], -_LOOKBACK).as_int()
            bars = _load_bars(CALENDAR.range(first, targets[-1]).tolist())
            for batch in batched(targets, 4):
                for day, _, frame in cls._calculate_batch(bars, batch):
                    yield day, frame

    @classmethod
    def _write_batch(
        cls, bars: DataBlock, dates: tuple[int, ...], overwrite: bool,
        sources: list[tuple[Path, tuple[int, int, int]]],
        anchors: dict[Path, tuple[int, int, int]],
    ) -> None:
        for date, index, frame in cls._calculate_batch(bars, dates):
            path = DB.path(cls.DB_SRC, cls.DB_KEY, date)
            with output_lock(path):
                if not overwrite and cls._complete(date):
                    continue
                # A checkpoint can suspend a loaded year while a rollback revises the inputs.
                # Never replace its result with a window from before that revision.
                for source, stamp in (*sources[index - _LOOKBACK:index + 1], *anchors.items()):
                    if _stamp(source) != stamp:
                        raise FileNotFoundError(f'Original trade/day revision no longer available: {source}')
                if not DB.save(frame, cls.DB_SRC, cls.DB_KEY, date, vb_level='never'):
                    raise OSError(f'Failed to persist Alpha158 at {date}')

    @classmethod
    def iter_backfill(
        cls, dates: Sequence[int], *, overwrite: bool = False,
        checkpoint: Callable[[int], None] | None = None, workers: int = 0, batch_days: int = 4,
    ) -> Iterator[int]:
        """Read one year plus warmup at a time. Yield only after all writers in a wave finish."""
        if not 0 <= workers <= 16 or not 1 <= batch_days <= 16:
            raise ValueError('Expected workers in 0..16 and batch_days in 1..16')
        targets = sorted(set(map(int, dates)))
        if not targets:
            return
        if targets[0] < cls.START_DATE or targets[-1] > cls.available_end():
            raise ValueError(f'Alpha158 dates outside available history: {targets[0]}..{targets[-1]}')
        concurrency = workers or min(4, max(1, MACHINE.cpu_count // 2))
        concurrency = min(concurrency, (len(targets) + batch_days - 1) // batch_days)
        # Avoid multiplying the process-wide torch thread pool by the number of batches.
        original = torch.get_num_threads()
        try:
            threads = 1 if concurrency > 1 else min(4, original)
            torch.set_num_threads(threads)
            with ThreadPoolExecutor(max_workers=concurrency, initializer=torch.set_num_threads,
                                    initargs=(threads,)) as pool:
                for year, group in groupby(targets, key=lambda d: d // 10000):
                    start = monotonic()
                    pending: list[int] = []
                    for i, date in enumerate(group):
                        if checkpoint and i % 16 == 0:
                            checkpoint(date)
                        if not overwrite and cls._complete(date):
                            yield date
                        else:
                            pending.append(date)
                    if not pending:
                        continue
                    first = CALENDAR.td(pending[0], -_LOOKBACK).as_int()
                    dates_with_warmup = CALENDAR.range(first, pending[-1]).tolist()
                    paths = [DB.path('trade', 'day', d, use_alt=True) for d in dates_with_warmup]
                    sources = [(path, _stamp(path)) for path in paths]
                    # A leading null can depend on a quote before the 61-session
                    # window. Pin those inputs before lookup and across checkpoints.
                    known = dict(zip(dates_with_warmup, sources, strict=True))
                    anchors: dict[Path, tuple[int, int, int]] = {}

                    def observe_day(day: int) -> None:
                        if day in known:
                            source, version = known[day]
                            anchors[source] = version
                        else:
                            source = DB.path('trade', 'day', day)
                            if source not in anchors:
                                anchors[source] = _stamp(source)

                    bars = _load_bars(dates_with_warmup, observe_day=observe_day)
                    for wave in batched(batched(pending, batch_days), concurrency):
                        if checkpoint:
                            checkpoint(wave[0][0])
                        futures = [pool.submit(cls._write_batch, bars, batch, overwrite, sources, anchors) for batch in wave]
                        for future in futures:
                            future.result()
                        for batch in wave:
                            yield from batch
                    del bars
                    Logger.stdout(f'Alpha158 {year} dates={len(pending)} workers={concurrency} '
                                  f'batch_days={batch_days} elapsed={monotonic() - start:.1f}s', vb_level=0)
        finally:
            torch.set_num_threads(original)
