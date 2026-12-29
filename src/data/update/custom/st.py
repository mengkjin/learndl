"""Publish listed stocks' effective ST status and consecutive exchange sessions."""
from __future__ import annotations

from src.data.util.st_history import STHistory
from src.proj import Base, CALENDAR, DB
from src.data.update.custom.basic import BasicCustomUpdater
from src.data.update.schedule import UpdateStage

__all__ = ['STUpdater', 'STHistory']


class STUpdater(BasicCustomUpdater):
    """Materialize effective ST status independently of portfolio risk exclusions."""

    UPDATE_STAGE = UpdateStage.AFTER_CORE
    DB_SRC = 'exposure'
    DB_KEY = 'st'
    START_DATE = 20050101
    SOURCE_DATE_FLOOR = ('trade', 'day')

    @classmethod
    def proceed_update(cls, start: int | None = None, end: int | None = None,
                       overwrite: bool = False, **kwargs) -> Base.UpdateFlag:
        first = max(start or cls.START_DATE, cls.START_DATE)
        last = CALENDAR.updated(end)
        if first > last:
            return Base.UpdateFlag.SKIPPED
        # The scheduled update must not bootstrap decades of data during the first daily run.
        # Explicit maintenance ranges keep the full history and the same run-length calculation.
        if kwargs.get('update_type') == Base.UpdateType.UPDATE and not overwrite:
            first = max(first, CALENDAR.td(last, -19).as_int())
        stored = set() if overwrite else set(DB.dates(cls.DB_SRC, cls.DB_KEY, start=first, end=last))
        dates = sorted(int(d) for d in DB.dates('trade', 'day', start=first, end=last) if d not in stored)
        if not dates:
            return Base.UpdateFlag.SKIPPED
        history = STHistory.load(dates[-1])
        unknown = 0
        for date in dates:
            frame = history.day(date)
            unknown += int(frame.st.isna().sum())
            if not DB.save(frame, cls.DB_SRC, cls.DB_KEY, date, overwrite=overwrite, vb_level='never'):
                raise RuntimeError(f'Unable to publish ST status at {date}')
        cls.logger.info(f'ST status: {len(dates)} sessions, {unknown} rows without name coverage')
        return Base.UpdateFlag.SUCCESS
