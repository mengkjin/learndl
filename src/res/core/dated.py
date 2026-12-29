"""Date selection and storage shared by in-memory signals and daily risk models."""
from __future__ import annotations

from copy import deepcopy
from typing import Generic, Protocol, Self, TypeVar

from src.proj import Base, Dates

__all__ = ['DatedModel', 'GeneralModel']


class _Daily(Protocol):
    @property
    def date(self) -> int: ...


_T = TypeVar('_T', bound=_Daily)


class DatedModel(Generic[_T]):
    """A dated collection. Disk-backed subclasses provide dates and a day loader."""

    def __init__(self, name: str = 'GeneralModel') -> None:
        self.models: dict[int, _T] = {}
        self.name = name

    def __repr__(self):
        return f'{self.__class__.__name__}({len(self.models)} days loaded)'

    def __len__(self):
        return len(self.models)

    def __bool__(self):
        return bool(self.models)

    def append(self, model: _T, override=False) -> Self:
        assert override or model.date not in self.models, model.date
        self.models[model.date] = model
        return self

    def available_dates(self) -> Dates:
        return Dates(list(self.models))

    def closest_avail_date(self, date: int = 99991231) -> int:
        days = self.available_dates().dates
        pos = days.searchsorted(date, side='right')
        return int(days[pos - 1]) if pos else -1

    def load_day_model(self, date: int) -> _T:
        return self.models[date]

    def _load(self, date: int) -> _T:
        model = self.load_day_model(date)
        if model.date != date:
            raise ValueError(f'{self.name} requested {date}, received {model.date}')
        self.append(model)
        return model

    def get_model(self, date: int, closest=True) -> _T | None:
        return self.get(date, closest)

    def get(self, date: int, closest=True) -> _T | None:
        if date in self.models:
            return self.models[date]
        selected = self.closest_avail_date(date) if closest else date
        if selected < 0 or (not closest and selected not in self.available_dates()):
            return None
        if selected in self.models:
            return self.models[selected]
        return self._load(selected)

    def has(self, date: int, closest=True) -> bool:
        if date in self.models:
            return True
        return self.closest_avail_date(date) >= 0 if closest else date in self.available_dates()

    def _preload_dates(self, dates: Base.alias.DateType, start: int, end: int) -> Dates:
        selected = self.available_dates().slice(None if start == -1 else start, None if end == -1 else end)
        if dates is not None:
            selected = selected.intersect(Base.ensure_date(dates))
        return selected

    def load_models(self, dates: Base.alias.DateType = None, start: int = -1, end: int = -1) -> Self:
        """Preload exact, available dates within inclusive bounds. -1 leaves a bound open."""
        selected = self._preload_dates(dates, start, end)
        for date in selected:
            if date not in self.models:
                self._load(date)
        return self

    def copy(self) -> Self:
        return deepcopy(self)

    def item(self) -> _T:
        assert len(self.models) == 1, f'expect 1 model , but got {len(self.models)}'
        return next(iter(self.models.values()))

    def subset(self, dates: Base.intDates) -> Self:
        new = self.copy()
        new.models = {d: self.models[d] for d in Dates(dates) if d in self.models}
        return new


GeneralModel = DatedModel
