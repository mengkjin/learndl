"""Format and report disk usage for the project's checkout."""
from __future__ import annotations

import shutil

from src.proj.env.path import PATH
from src.proj.log import Logger

__all__ = ['print_disk_space']


def _format_bytes(count: int) -> str:
    value = float(count)
    units = ('B', 'KB', 'MB', 'GB', 'TB', 'PB')
    index = 0
    while value >= 1024 and index < len(units) - 1:
        value /= 1024
        index += 1
    return f'{value:.2f} {units[index]}'


def print_disk_space() -> dict[str, str | float]:
    """Print and return the human-readable disk usage summary."""
    total, used, free = shutil.disk_usage(PATH.main)
    percent_used = used / total * 100 if total else 0
    info: dict[str, str | float] = {
        'path': str(PATH.main.absolute()),
        'total': _format_bytes(total),
        'used': _format_bytes(used),
        'free': _format_bytes(free),
        'pct_used': round(percent_used, 2),
        'pct_free': round(100 - percent_used, 2),
    }
    Logger.stdout_pairs(info, title='Disk Space Info:')
    return info
