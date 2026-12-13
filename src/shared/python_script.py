"""Execute a pipeline file with this checkout available to Python imports."""
from __future__ import annotations

from runpy import run_path
import sys

__all__ = ['main']


def main() -> None:
    sys.argv.pop(0)
    run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()
