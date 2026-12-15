"""Summarize named date ranges for operation logs."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from src.proj.log import Logger

__all__ = ['log_date_plan']


def log_date_plan(label: str, dates_by_name: Mapping[str, Sequence[int]], *, unit: str = 'trading days') -> None:
    """Log targets together when their date ranges and counts match."""
    ranges: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    complete = []
    for name, days in sorted(dates_by_name.items()):
        if len(days):
            ranges[min(days), max(days), len(days)].append(name)
        else:
            complete.append(name)
    for (first, last, count), names in sorted(ranges.items()):
        Logger.info(f'{label} | {first}–{last}, {count} {unit} | {", ".join(names)}', vb_level=0)
    if complete:
        Logger.info(f'{label} | no pending dates | {", ".join(complete)}', vb_level=0)
    elif not ranges:
        Logger.info(f'{label} | no targets', vb_level=0)
