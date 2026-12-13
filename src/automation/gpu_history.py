"""Export or merge sealed GPU summaries for an explicitly chosen host and isolated directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sqlite3
import sys
from time import time

from src.automation.console import logger
from src.automation.scheduling.gpu_accounting import export_gpu_history, restore_gpu_history
from src.shared.file_ops import atomic_json, real_tree

__all__ = ['main']

_LIMIT = 16 * 1024 * 1024


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['export', 'restore'])
    parser.add_argument('--host', required=True)
    parser.add_argument('--runtime', required=True, type=Path)
    parser.add_argument('--file', required=True, type=Path)
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[a-zA-Z0-9_.:-]{1,96}', args.host):
        parser.error('Specify the original source host')
    try:
        runtime, path = real_tree(args.runtime), real_tree(args.file)
        if args.action == 'export':
            if path.exists():
                raise ValueError('Choose a new export file')
            package = export_gpu_history(runtime, args.host, 0, int(time()))
            atomic_json(path, package)
            logger.info('Exported %d sealed GPU summaries', len(package['rows']))
        else:
            with path.open('rb') as stream:
                raw = stream.read(_LIMIT + 1)
            if len(raw) > _LIMIT:
                raise ValueError('GPU summary import is too large')
            count = restore_gpu_history(runtime, args.host, json.loads(raw))
            logger.info('Merged %d sealed GPU summaries', count)
    except (OSError, ValueError, sqlite3.Error, RecursionError) as exc:
        logger.error('GPU history operation failed: %s', exc)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
