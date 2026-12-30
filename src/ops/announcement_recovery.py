"""Start a finite announcement batch outside the daily lane and its systemd unit."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from src.ops.paths import ROOT
from src.shared.file_ops import atomic_json

__all__ = []


def _dispatch(folder: Path, unit: str) -> None:
    # System services do not normally inherit the login session's user bus.
    env = os.environ.copy()
    if 'XDG_RUNTIME_DIR' not in env:
        runtime = subprocess.check_output(
            ['loginctl', 'show-user', str(os.getuid()), '--property=RuntimePath', '--value'],
            text=True, timeout=5,
        ).strip()
        if not runtime:
            raise RuntimeError('No systemd user manager')
        env['XDG_RUNTIME_DIR'] = runtime
    subprocess.run([
        'systemd-run', '--user', '--quiet', '--collect', '--service-type=exec',
        f'--unit={unit}', f'--working-directory={ROOT}', '--property=NoNewPrivileges=yes',
        sys.executable, '-m', 'src.ops.announcement_recovery', '--managed', str(folder),
    ], env=env, check=True, timeout=15)


def _execute(folder: Path, managed: bool) -> None:
    # The user manager may have its own set of proxy variables.
    for name in list(os.environ):
        if name.lower() in {'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'}:
            del os.environ[name]
    from src.ops.patch_admission import business_lease, code_lease
    directory = folder.parent / 'scheduling'
    directory.mkdir(parents=True, exist_ok=True)
    lease = business_lease(directory) if managed else code_lease(directory, shared=True)
    with lease:
        from src.data.crawler.announcement.retry_worker import _main
        _main(folder)


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--dispatch')
    parser.add_argument('--managed', action='store_true')
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    folder: Path = args.folder
    try:
        if args.dispatch:
            _dispatch(folder, args.dispatch)
        else:
            _execute(folder, args.managed)
    except Exception as exc:
        phase = 'user service launch' if args.dispatch else 'startup'
        try:
            (folder / 'jobs.json').unlink()
        except FileNotFoundError:
            # The worker may already own the batch after a dispatch timeout.
            return
        atomic_json(folder / 'result.json', {
            'ok': False, 'summary': f'Announcement recovery {phase} failed ({type(exc).__name__})',
        })
        raise SystemExit(1) from exc


if __name__ == '__main__':
    _main()
