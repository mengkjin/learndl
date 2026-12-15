"""Start the CLI through its previous module entry point."""
from __future__ import annotations

from src.api.cli.launcher import DirectCallHub

__all__ = []

if __name__ == '__main__':
    DirectCallHub.go()
