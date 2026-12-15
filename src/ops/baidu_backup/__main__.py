"""Entry point for the installed backup worker."""
from __future__ import annotations

from .cli import main

__all__ = []

if __name__ == '__main__':
    raise SystemExit(main())
