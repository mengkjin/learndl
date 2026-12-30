"""Resolve index constituents and convert eligible securities to equal-weight portfolios."""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from src.proj import Base
from src.res.universe.universe import DEFAULT_EXCLUSIONS, UniverseMembers

if TYPE_CHECKING:
    from .portfolio import Portfolio

__all__ = ['Universe']


def _benchmark_members(name: str, date: int, write_cache: bool) -> pd.DataFrame:
    from .portfolio import Benchmark

    def constituents(index: str) -> pd.DataFrame:
        port = Benchmark(index).get(date, write_cache=write_cache)
        return port.to_dataframe().loc[:, ['date', 'secid']]

    if name in Benchmark.AVAILABLES:
        return constituents(name)
    if '+' in name:
        return pd.concat([constituents(index) for index in name.split('+')], ignore_index=True)
    raise ValueError(f'{name} is not a valid benchmark')


class Universe(UniverseMembers):
    """Portfolio-facing stock pool, including projected benchmark constituents."""

    def __init__(self, name: str, exclusion: str = DEFAULT_EXCLUSIONS, *, prepared_root=None, prepared_mode='off'):
        super().__init__(name, prepared_root=prepared_root, prepared_mode=prepared_mode,
                         benchmark_members=_benchmark_members)
        self.exclusion = exclusion

    def get(
        self, dates: Base.alias.DateType | Base.ALL = None, exclusions: str = DEFAULT_EXCLUSIONS,
        *, write_cache: bool = True,
    ) -> Portfolio:
        """Weight each eligible row equally per day before Port aggregates overlapping names."""
        from .portfolio import Portfolio

        members = self.members(dates, exclusions, write_cache=write_cache)
        return Portfolio.from_dataframe(members, name=self.name)
