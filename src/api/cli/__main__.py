"""Start the terminal menu with the canonical import path for reloads and new panes."""
from __future__ import annotations

from .launcher import DirectCallHub

__all__ = []


if __name__ == '__main__':
    DirectCallHub.go()
