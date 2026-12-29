"""
Top-level data update orchestrators for the full pipeline.

Classes
-------
CoreDataUpdater
    Drives Tushare and other-source downloaders (market data, financial statements,
    minute bars from BaoStock/RiceQuant).
SellsideDataUpdater
    Drives sell-side SQL and FTP downloaders (Dongfang L2, broker factor data).
CustomDataUpdater
    Compatibility export of the application-level Custom dispatcher.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TYPE_CHECKING

from src.proj import Base, CALENDAR, Logger
from src.data.download import (
    TushareDataDownloader , OtherSourceDownloader , SellsideSQLDownloader , # SellsideFTPDownloader
)
from src.shared.lazy_exports import lazy_exports

from .schedule import UpdateStage
from .hfm import JSDataUpdater

if TYPE_CHECKING:
    from src.api.pkgs.custom import CustomDataUpdater as CustomDataUpdater


__getattr__, __dir__, _compat = lazy_exports(globals(), {'src.api.pkgs.custom': ('CustomDataUpdater',)})
__all__ = ['CoreDataUpdater' , 'SellsideDataUpdater' , 'JSDataUpdater' , 'CustomDataUpdater']

class CoreDataUpdater(Base.SelectiveUpdateSupport):
    """Orchestrate updates for core market data (Tushare + other sources)."""

    @classmethod
    def selection_tree(cls) -> Base.UpdateMenuNode:
        return Base.UpdateMenuNode(
            label = 'Core' ,
            help = 'Tushare market/fina data and other minute-bar sources' ,
            children = [
                TushareDataDownloader.selection_tree() ,
                OtherSourceDownloader.selection_tree() ,
            ] ,
        )

    @classmethod
    def selective_update(
        cls ,
        selection : Sequence[str] ,
        * ,
        force : bool = False ,
        start : int | None = None ,
        end : int | None = None ,
        **kwargs : Any ,
    ) -> Base.UpdateFlag:
        tushare_keys = [key for key in selection if key.startswith(f'{TushareDataDownloader.SELECTION_PREFIX}.')]
        other_keys = [key for key in selection if key.startswith(f'{OtherSourceDownloader.SELECTION_PREFIX}.')]
        flags = Base.UpdateFlagList()
        if tushare_keys:
            flags += TushareDataDownloader.selective_update(
                tushare_keys , force = force , start = start , end = end , **kwargs)
        if other_keys:
            flags += OtherSourceDownloader.selective_update(
                other_keys , force = force , start = start , end = end , **kwargs)
        return flags.summarize() if flags else Base.UpdateFlag.SKIPPED

    @classmethod
    def update(cls) -> Base.UpdateFlagList:
        """Run incremental updates for Tushare and other data sources."""
        flags = Base.UpdateFlagList()
        flags += TushareDataDownloader.update()
        flags += OtherSourceDownloader.update()
        from src.data.loader.financial_data import report_free_cash_coverage

        try:
            report_free_cash_coverage(CALENDAR.update_to())
        except Exception as exc:
            Logger.warning(f'Computed cash flow coverage unavailable ({type(exc).__name__}: {exc})')
        return flags

    @classmethod
    def rollback(cls , rollback_date : int) -> Base.UpdateFlagList:
        """Rollback Tushare data to ``rollback_date``."""
        flags = Base.UpdateFlagList()
        flags += TushareDataDownloader.rollback(rollback_date)
        return flags

class SellsideDataUpdater(Base.SelectiveUpdateSupport):
    """Orchestrate updates for sell-side data (SQL and FTP sources)."""
    UPDATE_STAGE = UpdateStage.SELLSIDE
    SELECTION_PREFIX = 'sellside'

    @classmethod
    def selection_tree(cls) -> Base.UpdateMenuNode:
        from collections import defaultdict
        groups : dict[str , list[str]] = defaultdict(list)
        for key in SellsideSQLDownloader.available_factors():
            vendor = key.split('.' , 1)[0]
            groups[vendor].append(key)
        children : list[Base.UpdateMenuNode] = []
        for vendor in sorted(groups):
            leaves = [
                Base.UpdateMenuNode(
                    label = factor_key ,
                    key = f'{cls.SELECTION_PREFIX}.{factor_key}' ,
                    help = f'Sellside SQL factor {factor_key}' ,
                )
                for factor_key in sorted(groups[vendor])
            ]
            children.append(Base.UpdateMenuNode(
                label = vendor ,
                children = leaves ,
                help = f'Sellside factors from {vendor}' ,
            ))
        return Base.UpdateMenuNode(
            label = 'Sellside' ,
            children = children ,
            help = 'Sell-side SQL factor downloaders' ,
        )

    @classmethod
    def selective_update(
        cls ,
        selection : Sequence[str] ,
        * ,
        force : bool = False ,
        start : int | None = None ,
        end : int | None = None ,
        **kwargs : Any ,
    ) -> Base.UpdateFlag:
        prefix = f'{cls.SELECTION_PREFIX}.'
        keys = [key[len(prefix):] for key in selection if key.startswith(prefix)]
        if not keys:
            return Base.UpdateFlag.SKIPPED
        force , start , end = Base.resolve_force_range(force , start , end , key = 'sellside_sql')
        if force:
            assert start is not None and end is not None
            return SellsideSQLDownloader.update_dates(start , end , overwrite = True , keys = keys)
        return SellsideSQLDownloader.update_since(trace = 0 , keys = keys)

    @classmethod
    def update(cls) -> Base.UpdateFlagList:
        """Run incremental updates for sell-side SQL and FTP data sources."""
        flags = Base.UpdateFlagList()
        flags += SellsideSQLDownloader.update()
        # flags += SellsideFTPDownloader.update()
        return flags

    @classmethod
    def rollback(cls , rollback_date : int) -> Base.UpdateFlagList:
        """Rollback sell-side data (not yet implemented)."""
        flags = Base.UpdateFlagList()
        return flags
