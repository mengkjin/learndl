"""Launch the existing project entry points from a selected checkout."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

from src.automation.console import logger
from src.shared.project_root import checkout_python, execute_in_checkout, find_project_root

__all__ = ['launch_command', 'main']

_ENTRIES = {
    'cli': ('-m', 'src.api.calls'),
    'streamlit': ('-m', 'streamlit', 'run', 'src/api/interactive/launch.py', '--server.runOnSave=True'),
    'compare-models': ('scripts/5_test/3_compare_models.py',),
    'daily': ('-m', 'src.automation.scheduling.runner', 'legacy', 'daily_update'),
    'weekly': ('-m', 'src.automation.scheduling.runner', 'legacy', 'weekly_update'),
    'rcquant': ('-m', 'src.automation.scheduling.runner', 'legacy', 'rcquant_sec_backfill'),
    'install-schedules': ('-m', 'src.automation.scheduling.installer'),
    'register-machine': ('-m', 'src.automation.machine_registration'),
    'remote-operations': ('-m', 'src.automation.remote_operations'),
    'backup-state': ('-m', 'src.automation.backup_state_export'),
    'backup-prediction-check': ('-m', 'src.automation.backup_prediction_check'),
    'gpu-history': ('-m', 'src.automation.gpu_history'),
}


def launch_command(root: Path, entry: str, arguments: Sequence[str] = ()) -> list[str]:
    """Build a process argv without interpolating arguments into a shell command."""
    return [checkout_python(root), *_ENTRIES[entry], *arguments]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, help='Absolute or relative checkout root.')
    parser.add_argument('entry', choices=_ENTRIES)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    options = parser.parse_args(argv)
    try:
        root = find_project_root(options.checkout or __file__)
        if options.checkout is not None and root != options.checkout.resolve():
            raise ValueError(f'An explicit checkout must point at its root: {options.checkout}')
        command = launch_command(root, options.entry, options.arguments)
        return execute_in_checkout(root, command)
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error(str(exc))
    return 1


if __name__ == '__main__':
    sys.exit(main())
