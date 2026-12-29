"""Build factor DataBlocks on demand with each calculator's storage and normalization policy."""
from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import pandas as pd

from src.data.loader.loader import BlockLoader
from src.data.util import DataBlock
from src.proj import Base, CALENDAR, Const

if TYPE_CHECKING:
    from src.res.factor.calculator import FactorCalculator

__all__ = ['FactorLoader', 'FactorCategory1Loader']


class _FactorBlockLoader(BlockLoader):
    def __init__(
        self, normalize: bool, fill_method: Base.lit.FactorFillNanMethod, indent: int,
        vb_level: Base.lit.VerbosityLevel, notice_empty: bool, **factor_filters,
    ):
        super().__init__('factor', indent=indent, vb_level=vb_level)
        self.normalize = normalize
        self.fill_method: Base.lit.FactorFillNanMethod = fill_method
        self.notice_empty = notice_empty
        self.factor_filters = factor_filters

    def _read(
        self, calculators: Iterable[FactorCalculator], start: int | None, end: int | None,
        title: str, selection: str,
    ) -> DataBlock:
        frames: list[pd.DataFrame] = []
        with self.logger.timer(f'factor blocks reading [{title}]'):
            dates = CALENDAR.range(start, end, 'td')
            for calc in calculators:
                frame = calc.Loads(dates, normalize=self.normalize, fill_method=self.fill_method)
                if not frame.empty:
                    frames.append(frame.rename(columns={calc.factor_name: 'value'}).assign(feature=calc.factor_name))
        if not frames:
            if self.notice_empty:
                self.logger.alert1(f'no factors found for {selection} within {start} - {end}')
            return DataBlock()
        with self.logger.timer(f'factor blocks merging ({len(frames)} factors)', silent=len(frames) <= 1):
            values = pd.concat(frames).pivot_table('value', ['secid', 'date'], 'feature')
            return DataBlock.from_pandas(values)


class FactorLoader(_FactorBlockLoader):
    """Resolve named factors and optional registry filters only when loading."""

    def __init__(
        self, names: Base.alias.NamesType, normalize: bool = False,
        fill_method: Base.lit.FactorFillNanMethod = 'drop', *,
        indent: int = 1, vb_level: Base.lit.VerbosityLevel = 1,
        notice_empty: bool = True, **factor_filters,
    ):
        super().__init__(normalize, fill_method, indent, vb_level, notice_empty, **factor_filters)
        self.names = Base.ensure_name_list(names, [])

    def load(self, start: int | None = None, end: int | None = None, **kwargs) -> DataBlock:
        """Read named factors in the requested trading-day range."""
        from src.res.factor.calculator import FactorCalculator

        factors = FactorCalculator.iter(selected_factors=self.names, **self.factor_filters)
        return self._read(factors, start, end, f'{len(self.names)} factors', str(self.names))


class FactorCategory1Loader(_FactorBlockLoader):
    """Resolve a factor category and optional registry filters only when loading."""

    def __init__(
        self, category1: Base.lit.FactorCategory1, normalize: bool = False,
        fill_method: Base.lit.FactorFillNanMethod = 'drop', *,
        indent: int = 1, vb_level: Base.lit.VerbosityLevel = 1,
        notice_empty: bool = True, **factor_filters,
    ):
        super().__init__(normalize, fill_method, indent, vb_level, notice_empty, **factor_filters)
        self.category1: Base.lit.FactorCategory1 = category1

    @property
    def category0(self) -> str:
        """Return the parent category."""
        return Const.Factor.STOCK.cat1_to_cat0(self.category1)

    def load(self, start: int | None = None, end: int | None = None, **kwargs) -> DataBlock:
        """Read members of the requested category in the trading-day range."""
        from src.res.factor.calculator import FactorCalculator

        title = f'{self.category0} , {self.category1}'
        factors = FactorCalculator.iter(category0=self.category0, category1=self.category1, **self.factor_filters)
        return self._read(factors, start, end, title, title)
