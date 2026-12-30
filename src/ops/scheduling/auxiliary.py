"""Process entry point and stable job names for independent Watchdog helpers."""
from __future__ import annotations

import argparse

__all__ = ['NAMES']

NAMES = ('email_outbox', 'cli_recovery', 'task_monitor_cache', 'remote_monitor', 'remote_reports')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', choices=NAMES)
    options = parser.parse_args()

    from .auxiliary_jobs import worker

    raise SystemExit(worker(options.job))
