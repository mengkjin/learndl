"""ABC for database path"""
from __future__ import annotations
from typing import Literal , TypeAlias

__all__ = [
    'DF_SUFFIX', 'LEGACY_DB_SOURCES', 'RETIRED_DB_SOURCES', 'canonical_db_source',
    'SRC_ALTERNATIVES', 'DB_BY_NAME', 'DB_BY_DATE',
    'EXPORT_BY_NAME' , 'EXPORT_BY_DATE' , 'TAR_SUFFIXES']

DfSuffix : TypeAlias = Literal['feather' , 'parquet']
DF_SUFFIX : DfSuffix = 'feather'
TAR_SUFFIXES : tuple[str, ...] = ('.tar' , '.tar.gz' , '.tar.bz2' , '.tar.xz' , '.tar.zst')

LEGACY_DB_SOURCES = {
    f'{source}_ts': source for source in (
        'trade', 'labels', 'benchmark', 'membership', 'financial', 'holding',
        'analyst', 'index_daily', 'information',
    )
}
RETIRED_DB_SOURCES = frozenset(('trade_js', 'labels_js', 'benchmark_js', 'information_js'))


def canonical_db_source(source: str) -> str:
    """Resolve the former provider-based names and reject retired sources."""
    if source in RETIRED_DB_SOURCES:
        raise ValueError(f"Database source {source!r} was retired in v0.7.22")
    return LEGACY_DB_SOURCES.get(source, source)


SRC_ALTERNATIVES: dict[str, tuple[str, ...]] = {}
DB_BY_NAME: tuple[str, ...] = ('information', 'index_daily', 'index_daily_custom', 'market_daily')
DB_BY_DATE: tuple[str, ...] = (
    'models', 'sellside', 'exposure', 'trade', 'financial', 'analyst', 'labels',
    'benchmark', 'membership', 'holding', 'min_chars', 'crawler',
)
EXPORT_BY_NAME : tuple[str,...] = (
    'market_factor' , 'factor_stats_daily' , 'factor_stats_weekly' , 'pooling_weight'
)
EXPORT_BY_DATE : tuple[str,...] = (
    'pred' , 'stock' , 'stock_factor' , 'model_prediction' , 'universe'

)
for name in EXPORT_BY_NAME + EXPORT_BY_DATE:
    assert name not in DB_BY_NAME + DB_BY_DATE , f'{name} must not in DB_BY_NAME and DB_BY_DATE'
