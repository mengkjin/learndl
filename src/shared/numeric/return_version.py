"""Identify forward-return semantics in statistics, reports and experiment outputs."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
    from src.shared.model_report import ReportReader

__all__ = ['RETURN_VERSION', 'require_current_returns', 'report_return_version', 'require_current_report']

RETURN_VERSION = 'simple-compound-v2'


def require_current_returns(frame: pd.DataFrame, source: str) -> None:
    """Reject legacy, missing and mixed rows before use, including partial overwrites."""
    if ('return_version' not in frame or frame.empty or
            not frame['return_version'].eq(RETURN_VERSION).fillna(False).all()):
        raise ValueError(f'{source}: expected return_version={RETURN_VERSION}. '
                         'Keep historical data separate and rebuild in an isolated directory.')


def report_return_version(book: ReportReader) -> str | None:
    """Only a missing marker denotes a historical report. Malformed markers are errors."""
    if 'return_version' not in book.sheet_names:
        return None
    marker = book.table('return_version')
    if len(marker) != 1 or 'return_version' not in marker:
        raise ValueError(f'Invalid return_version in {book.path}')
    value = marker['return_version'].iloc[0]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'Invalid return_version in {book.path}')
    return value


def require_current_report(path: Path) -> None:
    """Refuse in-place reuse or replacement of a historical detailed report."""
    from src.shared.model_report import ReportReader

    with ReportReader(path) as book:
        if report_return_version(book) != RETURN_VERSION:
            raise ValueError(f'Isolate historical report before evaluation (return_version): {path}')
