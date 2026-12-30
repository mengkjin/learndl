"""Group tasks and reconstruct the links displayed by Task Center."""
from __future__ import annotations

from src.ops.tasks.training_evidence import SCHEDULE_TASK_ID, captured_script

__all__ = ['group_status', 'schedule_log_links']


def schedule_log_links(tasks, read_prefix):
    """Recover links from an explicit script run ID in older worklist logs."""
    links = {}
    scripts = {task['task_id'] for task in tasks if SCHEDULE_TASK_ID.fullmatch(task['task_id'])}
    if scripts:
        for task in tasks:
            if (task['task_id'].startswith('managed:scheduler:') and not task.get('linked_ids')
                    and task.get('cmd') == 'watchdog / idle_worklist / scheduler'):
                key = captured_script(read_prefix(task))
                if key in scripts:
                    links[task['task_id']] = [key]
    return links


def group_status(parent, parts):
    if parent != 'complete':
        return parent
    statuses = {part['status'] for part in parts}
    for status in ('error', 'killed', 'paused', 'stale', 'running', 'starting'):
        if status in statuses:
            return status
    return 'skipped' if statuses == {'skipped'} else parent
