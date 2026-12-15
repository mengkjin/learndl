"""Execute a pipeline file with this checkout available to Python imports."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from runpy import run_path
import sys

__all__ = ['as_script_main', 'main']


@contextmanager
def as_script_main(script_path: Path) -> Iterator[None]:
    """Point ``__main__.__file__`` at *script_path* for ScriptTool task recording."""
    main_module = sys.modules['__main__']
    previous_file = getattr(main_module, '__file__', None)
    main_module.__file__ = str(script_path.resolve())
    try:
        yield
    finally:
        main_module.__file__ = previous_file


def main() -> None:
    sys.argv.pop(0)
    run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()
