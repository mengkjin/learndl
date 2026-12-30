"""Inspect checkout state and run bounded Git commands for desktop and scheduled upgrades."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import signal
import time
import uuid
from pathlib import Path
import subprocess

from .config import runtime_dir

__all__ = ['GitUpdateError', 'run_git', 'clean_head', 'checkout_status', 'repository_blocker']


def clean_head(root: Path) -> str | None:
    """Return the local revision only when Git reports a clean work tree."""
    return checkout_status(root)[0]


def checkout_status(root: Path) -> tuple[str | None, str]:
    """Distinguish local edits from a failed Git check in the same observation."""
    def git(*args: str) -> bytes:
        return subprocess.check_output(
            ['git', '-C', str(root), *args], stderr=subprocess.DEVNULL, timeout=5,
            env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'},
        )

    try:
        if git('status', '--porcelain=v1', '--untracked-files=all', '--ignore-submodules=none'):
            return None, 'dirty'
        head = git('rev-parse', '--verify', 'HEAD').decode().strip()
        return (head, '') if head else (None, 'git_unavailable')
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None, 'git_unavailable'

class GitUpdateError(RuntimeError):
    pass


def _timeout_audit(root, args, pid, termination):
    # Never persist remote URLs, credentials, command output or arbitrary arguments.
    temporary = runtime_dir() / f'.git-timeout-{uuid.uuid4().hex}.tmp'
    try:
        temporary.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(dict(
            repository=str(root.resolve()), command=args[0], pid=pid,
            observed_at=datetime.now(timezone.utc).isoformat(), termination=termination)))
        temporary.replace(runtime_dir() / 'git-timeout.json')
    except OSError:
        pass  # Diagnostics must not prevent terminating a timed-out subprocess.
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def run_git(root: Path, args: list[str], deadline: float, *, allow_failure: bool = False) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise GitUpdateError('Git update time budget exhausted')
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='Never',
               GIT_OPTIONAL_LOCKS='0')
    # A non-interactive watchdog must never wait for an SSH password/passphrase.
    env.setdefault('GIT_SSH_COMMAND', 'ssh -o BatchMode=yes -o ConnectTimeout=10')
    command = ['git', '-c', 'core.hooksPath=/dev/null', '-c', 'submodule.recurse=false', '-C', str(root), *args]
    with subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, start_new_session=True) as process:
        try:
            output, _ = process.communicate(timeout=remaining)
        except subprocess.TimeoutExpired:
            _timeout_audit(root, args, process.pid, 'TERM requested')
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                _timeout_audit(root, args, process.pid, 'KILL required after 5-second TERM grace')
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.communicate(timeout=5)
            else:
                _timeout_audit(root, args, process.pid, 'Exited during TERM grace; no KILL sent')
            raise GitUpdateError('Git command timed out; inspect git-timeout.json for termination evidence') from None
        if process.returncode and not allow_failure:
            # Do not copy remote URLs/credential-helper diagnostics into watchdog state.
            raise GitUpdateError(f'git {args[0]} failed (exit {process.returncode}); inspect repository/authentication')
        if process.returncode:
            return ''
        return output.rstrip('\n') if '--porcelain=v1' in args else output.strip()


def repository_blocker(root: Path, deadline: float) -> str | None:
    if run_git(root, ['symbolic-ref', '--quiet', '--short', 'HEAD'], deadline, allow_failure=True) != 'master':
        return 'current branch is not master'
    from .git_block_notice import MARKERS, observe, observe_changes
    markers = []
    for name in MARKERS:
        path = Path(run_git(root, ['rev-parse', '--git-path', name], deadline))
        path = path if path.is_absolute() else root / path
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        markers.append(dict(path=str(path), mtime=info.st_mtime, size=info.st_size))
    observe(root, markers)
    if markers:
        return 'another Git operation is in progress: ' + ', '.join(item['path'] for item in markers)
    status = run_git(root, ['-c', 'core.quotePath=true', 'status', '--porcelain=v1', '--untracked-files=normal', '--ignore-submodules=none'], deadline)
    observe_changes(root, status)
    if status:
        return 'local changes or untracked files'
    return None
