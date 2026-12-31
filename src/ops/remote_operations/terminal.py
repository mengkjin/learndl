"""Launch an install-only SSH session in the administrator's native macOS Terminal."""
from __future__ import annotations

import os
from pathlib import Path
import re
from shlex import join, quote
import subprocess
import sys
import time
from uuid import uuid4

from src.shared.file_ops import real_tree
from .managed import UPGRADE_CLIENT, UPGRADE_HOST

__all__ = ['launch_install_terminal']


def _command(checkout: Path, installer: Path, revision: str, digest: str) -> str:
    if (not checkout.is_absolute() or installer.is_absolute() or '..' in installer.parts
            or not str(checkout).isprintable() or not str(installer).isprintable()):
        raise ValueError('Invalid configured remote project location')
    remote = join(['cd', str(checkout)]) + ' && ' + join([
        'bash', str(installer), 'authorize-install', '--expected-head', revision, '--expected-digest', digest,
    ])
    return join([
        '/usr/bin/ssh', '-t', '-a', '-x', '-S', 'none', '-oStrictHostKeyChecking=yes',
        '-oClearAllForwardings=yes', '-oPermitLocalCommand=no', '-oEscapeChar=none', UPGRADE_HOST, remote,
    ])


def _prepare(directory: Path, command: str) -> Path:
    """Reserve the launch until Terminal takes over the same BSD lock and removes the file."""
    import fcntl

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('Watchdog terminal directory must be private')
    guard = real_tree(directory / 'launch.lock')
    with guard.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('A Watchdog terminal is already open') from None
        for pending in directory.glob('watchdog-*.command'):
            if time.time() - pending.lstat().st_mtime < 120:
                raise RuntimeError('A Watchdog terminal is already opening')
            pending.unlink()
        script = directory / f'watchdog-{uuid4().hex}.command'
        # No Apple Events, shell input, redirected SSH streams or askpass helper.
        # The window follows the user's Terminal profile on a clean exit.
        content = f'''#!/bin/sh
exec 9>>{quote(str(guard))} || exit 1
/usr/bin/lockf -t 0 9 || exit 1
/bin/rm "$0" || exit 1
SSH_ASKPASS_REQUIRE=never {command}
status=$?
exec 9>&-
if [ "$status" -ne 0 ]; then
    /bin/stty -echo
    /usr/bin/printf '\\nWatchdog authorization failed (exit %s). Closing in 30 seconds.\\n' "$status"
    /bin/sleep 30
fi
exit "$status"
'''
        with os.fdopen(os.open(script, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700), 'w') as stream:
            stream.write(content)
        return script


def launch_install_terminal(revision: str, digest: str) -> None:
    """Open only the configured server's installer. A successful launch is not an approval."""
    if sys.platform != 'darwin':
        raise RuntimeError('Watchdog authorization requires macOS Terminal')
    if not re.fullmatch(r'[0-9a-f]{40}(?:[0-9a-f]{24})?', revision) or not re.fullmatch(r'[0-9a-f]{64}', digest):
        raise ValueError('Invalid Watchdog installation identity')
    from src.proj import MACHINE, PATH

    if MACHINE.name != UPGRADE_CLIENT:
        raise ValueError('Watchdog authorization requires the registered administrator computer')
    command = _command(MACHINE.machine_main_path(UPGRADE_HOST), PATH.runs.relative_to(PATH.main) / 'install_schedules.sh',
                       revision, digest)
    script = _prepare(real_tree(PATH.runtime / 'watchdog-terminal'), command)
    try:
        subprocess.run(['/usr/bin/open', '-a', '/System/Applications/Utilities/Terminal.app', str(script)],
                       check=True, timeout=10, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        script.unlink(missing_ok=True)
        raise RuntimeError('Could not open macOS Terminal') from None
