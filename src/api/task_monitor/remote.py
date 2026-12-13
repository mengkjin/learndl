"""Bounded, restartable task log publication over the Syncthing share."""
from __future__ import annotations

import json
import time
from pathlib import Path

from src.shared.file_ops import atomic_json
from . import business_schedule
from .remote_transport import CHUNK_BYTES, ROUND_BYTES, RETENTION, Publisher, task_key

__all__ = [
    'CHUNK_BYTES', 'ROUND_BYTES', 'RETENTION', 'Publisher', 'task_key', 'retain_log',
    'collect', 'publish_once', 'read_volume', 'settings',
]


def settings(runtime=None):
    from src.automation.artifact_exchange.core import Config, sandboxed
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


def collect(repository, *, now: float, pending_ids=(), since=None, hidden=None) -> list[dict]:
    """Read recent or active tasks and refresh tasks still awaiting publication or release."""
    from .core import MONITOR_STATUS
    tasks = []
    since = now - RETENTION if since is None else since
    if repository.db_path.exists():
        with repository._connect() as db:
            records = db.execute(
                f"SELECT *, {MONITOR_STATUS} AS monitor_status FROM task_records "
                "WHERE status IN ('starting','running') OR end_time >= ? OR task_id IN (SELECT value FROM json_each(?))",
                (since, json.dumps([key for key in pending_ids if not key.startswith('managed:')])),
            ).fetchall()
        from dataclasses import replace
        captures = {path.name.partition('.')[2].removesuffix('.md'): path
                    for path in (repository.runtime_dir / 'crash_protector').glob('*.md')}
        for row in records:
            task = repository._snapshot(row)
            log = captures.get(task.task_id.replace('/', '_'))
            if log is None:
                with repository._connect() as db:
                    output = db.execute('SELECT file_path FROM task_exit_files WHERE task_id=? ORDER BY id LIMIT 1', (task.task_id,)).fetchone()
                log = Path(output[0]) if output and Path(output[0]).suffix.lower() in {'.md', '.txt', '.log', '.html'} else None
            tasks.append(replace(task, crash_log=log))
    # Ship both records so either log can be opened independently.
    hidden = set() if hidden is None else hidden
    tasks.extend(repository._managed_tasks(detail=True, since=since, hidden=hidden, tracked_ids=pending_ids))
    result = []
    for task in tasks:
        log = task.crash_log or (task.exit_files[0] if task.exit_files else None)
        result.append(dict(task_id=task.task_id, script=task.script, cmd=task.cmd,
                           status=task.status, pid_alive=task.pid_alive, start_time=task.effective_start,
                           end_time=task.end_time, log=str(log) if log else None,
                           phase=task.managed_phase, linked_ids=list(task.linked_ids),
                           exit_code=task.exit_code, scheduler_events=task.scheduler_events))
    return result


def publish_once() -> int:
    import portalocker
    from src.automation.paths import ROOT
    from .core import TaskMonitorRepository
    from .patch_progress import publish
    config, enabled = settings()
    if not enabled:
        return 0
    private = config.state / 'remote_monitor'
    private.mkdir(parents=True, exist_ok=True)
    try:
        with portalocker.Lock(str(private / 'publish.lock'), timeout=0):
            publisher = Publisher(config.shared_root, config.state, config.source_host,
                                  cleanup=config.task_log_cleanup)
            state_path = private / 'state.json'
            state = json.loads(state_path.read_text()) if state_path.exists() else {'tasks': {}}
            pending_ids = {json.loads(path.read_text())['task_id'] for path in (private / 'pending').glob('*.json')}
            pending_ids.update(record['task']['task_id'] for record in state['tasks'].values())
            repository = TaskMonitorRepository()
            heartbeat = repository.runtime_dir / 'scheduling/auxiliary/remote_monitor.json'
            health = json.loads(heartbeat.read_text()) if heartbeat.exists() else {}
            health.update(status='running', last_attempt=time.time())
            atomic_json(heartbeat, health)
            try:
                sampled_at = time.time()
                publish(ROOT, repository.runtime_dir, config)
                from src.automation.artifact_exchange.share import RUNTIME_STATE
                from src.automation.scheduling.data_maintenance import snapshot
                destination = RUNTIME_STATE.root(config.shared_root) / task_key(config.source_host)
                from src.automation.scheduling.model_update_health import FILENAME, read_health

                if model_health := read_health(repository.runtime_dir / 'scheduling'):
                    RUNTIME_STATE.publish_json(destination / FILENAME, {'host': config.source_host, **model_health})
                maintenance = snapshot(repository.runtime_dir / 'scheduling')
                if maintenance:
                    RUNTIME_STATE.publish_json(destination / 'data-maintenance.json', maintenance)
                business = business_schedule.snapshot(repository.runtime_dir / 'scheduling', now=sampled_at)
                if business:
                    RUNTIME_STATE.publish_json(destination / business_schedule.FILENAME, dict(business))
                hidden = set()
                collected_at = state.get('collected_at') if state.get('run_links') else None
                since = collected_at if isinstance(collected_at, (int, float)) else sampled_at - RETENTION
                tasks = collect(repository, now=sampled_at, pending_ids=pending_ids,
                                since=since - 60, hidden=hidden)
                limits = {}
                deadline = time.monotonic() + 20
                packet = publisher.tick(tasks, limits=limits, hidden=hidden)
                while any(task['offset'] < task['size'] for task in packet['tasks']):
                    from src.automation.scheduling.autofix_store import state_dir
                    from src.automation.scheduling.worker_bootstrap import wait_for_code
                    if time.monotonic() >= deadline or wait_for_code(state_dir(), 'remote_monitor'):
                        break
                    offsets = [(task['key'], task['generation'], task['offset']) for task in packet['tasks']]
                    packet = publisher.tick(tasks, limits=limits, hidden=hidden)
                    if offsets == [(task['key'], task['generation'], task['offset']) for task in packet['tasks']]:
                        break
            except Exception as exc:
                health.update(status='error', error=f'{type(exc).__name__}: {exc}', finished_at=time.time())
                atomic_json(heartbeat, health)
                raise
            health.update(status='complete', error=None, last_success_at=packet['sampled_at'], finished_at=time.time())
            atomic_json(heartbeat, health)
            # Sample after the established publication so GPU probe failures do not delay its heartbeat.
            from src.automation.scheduling.host_status import publish_host_status

            publish_host_status(config, ROOT, repository.runtime_dir, private, business=business or {})
            from src.automation.remote_operations.service import mailbox_tick

            mailbox_tick(config)
    except portalocker.LockException:
        return 0
    return 0


def read_volume(root: Path, task: dict, number: int) -> str | None:
    """Read exactly one advertised volume, tolerating out-of-order delivery."""
    if number < 0 or number * CHUNK_BYTES >= task['offset']:
        return None
    if 'segments' in task:
        from .remote_reader import RemoteCache
        return RemoteCache().text(root, task, number * CHUNK_BYTES,
                                  min((number + 1) * CHUNK_BYTES, task['offset']))
    path = root / 'tasks' / task_key(task['task_id']) / f"{int(task['generation'])}-{number:08d}.bin"
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    expected = min(CHUNK_BYTES, task['offset'] - number * CHUNK_BYTES)
    if len(data) < expected:
        return None
    # Decode with adjacent bytes so UTF-8 spanning a volume boundary remains intact.
    prefix = b''
    if number:
        previous = path.with_name(f"{int(task['generation'])}-{number - 1:08d}.bin")
        try:
            prefix = previous.read_bytes()[-3:]
        except FileNotFoundError:
            pass
    import codecs
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    if prefix:
        decoder.decode(prefix, final=False)
    return decoder.decode(data[:expected], final=False)
