"""Recognize the calendar date in a declared partition filename."""
from __future__ import annotations

from datetime import date

__all__ = ['partition_date']


def partition_date(name: str, *, prefix: str, suffix: str) -> date | None:
    """Read a visible exact ``prefixYYYYMMDDsuffix`` filename."""
    if (name.startswith('.') or not name.startswith(prefix) or not name.endswith(suffix)
            or len(name) != len(prefix) + 8 + len(suffix)):
        return None
    token = name[len(prefix):len(prefix) + 8]
    if token.startswith('0') or not token.isascii() or not token.isdigit():
        return None
    try:
        return date.fromisoformat(token)
    except ValueError:
        return None
