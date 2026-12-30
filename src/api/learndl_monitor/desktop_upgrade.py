"""Launch a single desktop upgrade check using the current console preferences."""
from __future__ import annotations

from pathlib import Path
import sys

from .preferences import Preferences
from .services import SERVICES

__all__ = ['enabled', 'main']


def enabled(state: Path) -> bool:
    return Preferences(state, SERVICES).read().get('desktop_auto_upgrade') is True


def main() -> None:
    from src.ops.scheduling.config import runtime_dir
    from .services import ROOT, STATE

    if sys.argv[1] == '--manual':
        from src.ops.upgrade_requests import desktop_tick

        desktop_tick(ROOT, runtime_dir())
    else:
        from src.ops.scheduling.desktop_upgrade import tick

        tick(ROOT, runtime_dir(), sys.argv[1], enabled=lambda: enabled(STATE))


if __name__ == '__main__':
    main()
