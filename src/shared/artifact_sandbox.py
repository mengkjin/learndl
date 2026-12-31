"""Detect Autofix isolation independently of cached artifact configuration."""
from __future__ import annotations

import os
from pathlib import Path

__all__ = ['sandboxed']


def sandboxed() -> bool:
    return bool(os.environ.get('LEARNDL_AUTOFIX_ID')) or Path('/run/learndl-autofix.json').exists()
