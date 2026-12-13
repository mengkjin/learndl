"""Rebuild listing reference prices affected by repaired quote sessions."""
from __future__ import annotations

from pathlib import Path
import json

import pandas as pd

from src.automation.scheduling.rollback_control import RollbackWindow
from src.data.util.prices import adjusted
from src.data.util.prices.listing import build_listing_prices
from src.proj import CALENDAR, DB
from src.shared.file_ops import atomic_json

from .rollback_transaction import RollbackStage

__all__ = ['listing_price_stage']


def _read_table(path: Path, receipt: Path) -> tuple[pd.DataFrame, dict[str, list[int] | None]]:
    if not path.is_file() or not receipt.is_file():
        raise ValueError('Rollback requires an initialized listing reference table and its daily source receipt')
    table = DB.load('information', 'list_day_price', vb_level='never', missing_ok=False)
    if table.empty or not table['secid'].is_unique:
        raise ValueError('The existing listing reference table is empty or has duplicate securities')
    sources = json.loads(receipt.read_text())
    if not isinstance(sources, dict):
        raise ValueError('Invalid listing price source receipt')
    return table, sources


def listing_price_stage(window: RollbackWindow) -> RollbackStage:
    """Refresh listing dates within the corrected quote window and keep other rows."""
    path = DB.path('information', 'list_day_price')
    receipt = path.with_suffix('.source.json')
    description = DB.path('information', 'description')
    days = tuple(map(int, CALENDAR.range(window.source_start, window.cutoff, 'td', until_today=False)))
    source_paths = {date: DB.path('trade', 'day', date) for date in days}
    if not days or days[0] != window.source_start or days[-1] != window.cutoff:
        raise ValueError('Listing references require a complete trading-day rollback window')
    _read_table(path, receipt)

    def calculate() -> tuple[pd.DataFrame, dict[str, list[int] | None]]:
        old, sources = _read_table(path, receipt)
        replacement = build_listing_prices(refresh_dates=days, only_listing_dates=days)
        preserved = old.loc[~old['list_dt'].isin(days)]
        previously_affected = old.loc[old['list_dt'].isin(days), 'secid']
        if preserved['secid'].isin(replacement['secid']).any():
            raise ValueError('Rollback listing metadata would replace a reference outside the affected sessions')
        previously_valid = old.loc[old['secid'].isin(previously_affected) & old['adj_list_price'].notna(), 'secid']
        valid = replacement.loc[replacement['adj_list_price'].notna(), 'secid']
        if not previously_valid.isin(valid).all():
            raise ValueError('The corrected quotes cannot reconstruct previously valid listing prices')
        stamps = {str(date): adjusted.stamp(source) for date, source in source_paths.items()}
        if any(value is None for value in stamps.values()):
            raise ValueError('A corrected quote session is missing for listing prices')
        combined = pd.concat([preserved, replacement], ignore_index=True)
        return combined.sort_values('secid').reset_index(drop=True), sources | stamps

    def write() -> None:
        with adjusted.price_lock():
            expected, stamps = calculate()
            adjusted.atomic_frame(expected, path)
            atomic_json(receipt, stamps)

    def verify() -> None:
        expected, stamps = calculate()
        published, sources = _read_table(path, receipt)
        pd.testing.assert_frame_equal(published.sort_values('secid').reset_index(drop=True), expected, check_dtype=False)
        if any(sources.get(str(date)) != stamps[str(date)] for date in days):
            raise ValueError('The listing reference receipt has stale quote sources')

    return RollbackStage('listing-prices', (path, receipt), write, verify, inputs=(description,),
                         requires=tuple(source_paths.values()))
