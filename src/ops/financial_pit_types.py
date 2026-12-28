"""Describe the shared scan evidence exchanged between replay, mail and local review."""
from __future__ import annotations

from typing import NotRequired, TypedDict

__all__ = ['Issue', 'ScanError', 'Report']

Issue = TypedDict('Issue', {
    'table': str, 'secid': int, 'period': int, 'from': int, 'through': int, 'kind': str, 'blocking': bool,
    'modes': list[str], 'fields': list[str], 'candidates': list[str], 'rows': list[dict],
})


class ScanError(TypedDict):
    table: str
    period: int
    error: str


class Report(TypedDict):
    identity: str
    through: int
    partitions: int
    checked: int
    errors: list[ScanError]
    issues: list[Issue]
    counts: dict[str, int]
    coverage: NotRequired[dict[str, list[int]]]
