"""Identify forward-return semantics in statistics, reports and experiment outputs."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
    from src.shared.model_report import ReportReader

__all__ = ['RETURN_VERSION', 'require_current_returns', 'report_return_version', 'resume_report_version',
           'MIXED_RETURN_VERSION', 'check_stats_history', 'factor_cache_dir', 'require_current_report']

RETURN_VERSION = 'simple-compound-v2'
MIXED_RETURN_VERSION = 'mixed-legacy-simple-compound-v2'


def check_stats_history(frame: pd.DataFrame, source: str) -> None:
    """Existing rows may predate versioning. Missing markers stay missing on append."""
    if 'return_version' in frame and not frame['return_version'].dropna().eq(RETURN_VERSION).all():
        raise ValueError(f'{source}: unknown return_version in factor statistics')


def factor_cache_dir(root: Path) -> Path:
    """Resume in the original flat cache unless a current cache has already been built."""
    current = root / RETURN_VERSION
    if not current.is_dir() and any((root / name).is_dir() for name in ('ic', 'ic_indus', 'group_perf')):
        return root
    return current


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


def resume_report_version(path: Path, snapshot: Path, *, strict: bool) -> str | None:
    """Use the same generation for scanning, cache selection, publication and resume."""
    from src.shared.model_report import ReportReader

    root = snapshot / 'factor_perf_test' / 'factor_stats'
    legacy_cache = factor_cache_dir(root) == root
    version = RETURN_VERSION
    if path.is_file():
        with ReportReader(path) as book:
            version = report_return_version(book)
    if version not in (None, RETURN_VERSION, MIXED_RETURN_VERSION):
        raise ValueError(f'Unknown return_version in {path}')
    if strict and (legacy_cache or version != RETURN_VERSION):
        raise ValueError(f'FactorSeq requires return_version={RETURN_VERSION}: {path}')
    if legacy_cache and version == RETURN_VERSION:
        return MIXED_RETURN_VERSION
    return version


def require_current_report(path: Path) -> None:
    """Require a fully current detailed report for strict consumers."""
    from src.shared.model_report import ReportReader

    with ReportReader(path) as book:
        if report_return_version(book) != RETURN_VERSION:
            raise ValueError(f'Isolate historical report before evaluation (return_version): {path}')
