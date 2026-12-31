"""Hand off closed task captures to the remote publisher's pending directory."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.shared.file_ops import atomic_json

__all__ = ['retain_log', 'settings', 'task_key']


def task_key(task_id: str) -> str:
    """Use the existing digest for log paths and host keys."""
    return hashlib.sha256(task_id.encode()).hexdigest()


def settings(runtime: Path | None = None):
    """Read the installed remote log publication setting."""
    from src.shared.artifact_config import Config
    from src.shared.artifact_sandbox import sandboxed
    config = Config.load()
    if runtime is None:
        from src.proj import PATH
        runtime = PATH.runtime
    installed = runtime / 'scheduling' / 'installed.json'
    jobs = json.loads(installed.read_text()).get('watchdog', {}).get('jobs', {}) if installed.exists() else {}
    return config, (config.enabled and config.role == 'publisher' and not sandboxed()
                    and jobs.get('remote_monitor', {}).get('enabled', False))


def retain_log(path: Path, task_id: str) -> bool:
    """Move a closed capture before its normal deletion, without copying its bytes."""
    config, enabled = settings()
    if not enabled:
        return False
    destination = config.state / 'remote_monitor' / 'pending' / (task_key(task_id) + '.md')
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(destination.with_suffix('.json'), {'task_id': task_id})
    path.replace(destination)
    return True
