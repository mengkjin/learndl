"""Shared registration, calendar and logging contract for Custom jobs."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

from src.proj import Base , CALENDAR
from src.proj.db.interface.db_path import DBPath
from .schedule import UpdateStage, ordered_names

__all__ = ['BasicCustomUpdater', 'BasicCustomUpdaterMeta']

class BasicCustomUpdaterMeta(type):
    """
    Metaclass that auto-registers all ``BasicCustomUpdater`` subclasses.

    Each concrete subclass must implement ``proceed_update``; the metaclass enforces
    this at class creation time and raises ``AssertionError`` if it is missing.
    """
    registry: dict[str, type[BasicCustomUpdater]] = {}
    def __new__(cls , name , bases , dct):
        """Create the class and register it (excluding the abstract base itself)."""
        new_cls = super().__new__(cls , name , bases , dct)
        if name != 'BasicCustomUpdater':
            assert name not in cls.registry or cls.registry[name].__module__ == new_cls.__module__ , \
                f'{name} in module {new_cls.__module__} is duplicated within {cls.registry[name].__module__}'
            assert 'proceed_update' in new_cls.__dict__  , \
                f'{name} must implement proceed_update method'
            cls.registry[name] = cast('type[BasicCustomUpdater]', new_cls)
        return new_cls

class BasicCustomUpdater(Base.BasicUpdater , metaclass=BasicCustomUpdaterMeta):
    """
    Implement proceed_update in a market transformation or research producer.
    The application discovers and orders both domains before executing any job.
    """
    START_DATE : int = 20170101
    SOURCE_DATE_FLOOR: tuple[str, str] | None = None
    SELECTION_KEY: str | None = None
    UPDATE_STAGE: UpdateStage = UpdateStage.AFTER_RISK
    UPDATE_ORDER : int = 0
    DEPENDS_ON : tuple[str, ...] = ()

    @classmethod
    def iter_updaters(cls) -> Iterator[type[BasicCustomUpdater]]:
        """Legacy discovery entry point for callers enumerating Custom tasks."""
        cls.import_updaters()
        yield from cls.registered_updaters()

    @classmethod
    def registered_updaters(cls) -> Iterator[type[BasicCustomUpdater]]:
        """Validate the entire graph before exposing the first ready task."""
        names = ordered_names(cls.registry)
        aliases: set[str] = set()
        for name in names:
            updater = cls.registry[name]
            if getattr(updater, 'UPDATE_STAGE', None) == UpdateStage.SELLSIDE:
                raise ValueError(f'{name} cannot run inside the sellside download')
            key = getattr(updater, 'SELECTION_KEY', None)
            if key is not None:
                if key in aliases or key.split('.')[0] in ('core', 'custom', 'sellside', 'announcement'):
                    raise ValueError(f'Duplicate or reserved updater key: {key}')
                aliases.add(key)
        for name in names:
            yield cls.registry[name]

    @classmethod
    def import_updaters(cls) -> None:
        """Support direct registry callers through the legacy composition entry point."""
        from .custom import discover_updaters

        discover_updaters()

    @classmethod
    def force_range(cls, start: int, end: int, *, indent: int = 0,
                    vb_level: Base.lit.VerbosityLevel = 1, **kwargs) -> Base.UpdateFlag:
        """Keep the menu's exact overwrite range, including jobs without a RECALC hook."""
        cls.SetClassVB(vb_level, indent)
        cls.logger.note(f'Recalculate from {start} to {end}!')
        status = Base.UpdateFlag(cls.proceed_update(start=start, end=end, overwrite=True, **kwargs))
        cls._private_handle_update_output(status, update_type=Base.UpdateType.RECALC, start=start, end=end)
        return status

    @classmethod
    def effective_start_date(cls) -> int:
        """Resolve the configured lower bound against current source availability."""
        if cls.SOURCE_DATE_FLOOR is None:
            return cls.START_DATE
        return max(cls.START_DATE, DBPath(*cls.SOURCE_DATE_FLOOR).min_date(use_alt=True, cache=False))

    @classmethod
    def parse_update_input(cls , update_type : Base.UpdateType , rollback_date : int | None = None ,
        start : int | None = None , end : int | None = None , **kwargs) -> dict[str , Any]:
        """Clamp ``[start, end]`` with ``CALENDAR.update_schedule`` (testing vs production)."""
        if update_type == Base.UpdateType.UPDATE:
            start , end = CALENDAR.update_schedule(cls.effective_start_date())
            overwrite = False
        elif update_type == Base.UpdateType.ROLLBACK:
            assert rollback_date is not None , 'rollback_date is required for rollback'
            start , end = CALENDAR.update_schedule(rollback_date)
            overwrite = True
        elif update_type == Base.UpdateType.RECALC:
            cls.logger.warning(f'Recalculating {cls.__name__} over a long range may take time.')
            assert start is not None and end is not None , 'start and end are required for recalculate'
            start , end = CALENDAR.update_schedule(max(start , cls.effective_start_date()) , end)
            overwrite = True
        else:
            raise ValueError(f'Invalid Custom update type: {update_type}')
        return {
            'start' : start ,
            'end' : end ,
            'overwrite' : overwrite ,
        }

    @classmethod
    def proceed_update(cls , start : int = START_DATE , end : int | None = None , overwrite : bool = False , **kwargs) -> Base.UpdateFlag:
        """proceed the update , input parameters are secured to be start , end , overwrite"""
        raise NotImplementedError(f'proceed_update is not implemented for {cls.__name__}')
