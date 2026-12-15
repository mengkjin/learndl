"""Process-local views of queues persisted in the task database."""
from __future__ import annotations
from typing import Any
from collections.abc import Sequence
from pathlib import Path

from src.proj import Base

from .contracts import RunStatus

from .item import TaskItem
from .database import TaskDatabase

__all__ = ['TaskQueue']

class TaskQueue:
    """Ordered, in-memory collection of :class:`TaskItem` objects backed by :class:`TaskDatabase`.

    Maintains at most *max_queue_size* items (oldest evicted first).  Supports
    filtered views, batch refresh from the database, and task status counts.

    Parameters
    ----------
    queue_id:
        Name of the queue to load; defaults to the most recently created queue.
    max_queue_size:
        Maximum number of items to keep in memory (None = unlimited).
    task_db:
        Shared database instance; a new one is created if not supplied.
    """
    _instance : TaskQueue | None = None

    def __new__(cls , *args , **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self , queue_id : str | None = None , max_queue_size : int | None = 100 , task_db : TaskDatabase | None = None) -> None:
        assert max_queue_size is None or max_queue_size > 0 , 'max_queue_size must be None or greater than 0'
        self.task_db = task_db or TaskDatabase()
        self.queue_id = queue_id or self.task_db.active_queue()
        self.task_db.new_queue(self.queue_id , exist_ok = True)
        self.max_queue_size = max_queue_size
        self.reload()

    def __iter__(self):
        """Iterate over task IDs in queue insertion order."""
        return iter(self.queue.keys())

    def __len__(self) -> int:
        """Return the number of tasks currently held in the queue."""
        return len(self.queue)

    def __repr__(self) -> str:
        """Return a debug string showing queue_id, size limit, and current length."""
        return f"TaskQueue(queue_id={self.queue_id},max_queue_size={self.max_queue_size},length={len(self)})"

    def __contains__(self, item : TaskItem) -> bool:
        """Return True if *item* is present in the queue."""
        return item in self.queue.values()

    def get(self, task_id : str | None = None) -> TaskItem | None:
        """Return the :class:`TaskItem` with the given *task_id*, or None."""
        if task_id is None:
            return None
        return self.queue.get(task_id)

    def keys(self):
        """Return task-ID keys from the underlying queue dict."""
        return self.queue.keys()

    def values(self):
        """Return :class:`TaskItem` values from the underlying queue dict."""
        return self.queue.values()

    def items(self):
        """Return ``(task_id, TaskItem)`` pairs from the underlying queue dict."""
        return self.queue.items()

    @property
    def empty(self) -> bool:
        """True if the queue contains no task items."""
        return Base.empty(self.queue)

    def reload(self) -> None:
        """Re-fetch all queue tasks from the database and do an initial refresh."""
        self.queue = {task.id: task.set_task_db(self.task_db) for task in self.task_db.get_queue_tasks(self.queue_id, self.max_queue_size)}
        self.refresh()

    def queue_content(self) -> dict[str, dict]:
        """Return a snapshot dict of ``{task_id: task_dict}`` after refreshing."""
        self.refresh()
        return {task.id: task.to_dict() for task in self.queue.values()}

    def add(self, item : TaskItem) -> None:
        """Append *item* to the queue, evicting the oldest entry if over the size limit.

        Also persists the association in the database.
        """
        assert item.id not in self.queue , f'TaskItem {item.id} already exists'
        self.task_db.add_queue_task(self.queue_id, item.id, move_to_end=True)
        self._remember(item)

    def _remember(self, item: TaskItem) -> None:
        self.queue[item.id] = item
        if self.max_queue_size and len(self.queue) > self.max_queue_size:
            self.queue.pop(list(self.queue.keys())[0])

    def create_item(self , script : Base.strPath | None = None , source : str | None = None) -> TaskItem:
        """Create a new :class:`TaskItem`, persist it, and add it to this queue."""
        return TaskItem.create(script, source=source, queue=self)

    def delist(self, item : TaskItem) -> None:
        """Remove *item* from the in-memory queue and its database queue association.

        The underlying task record is NOT deleted.
        """
        self.task_db.del_queue_task(self.queue_id, item.id)
        self.queue.pop(item.id, None)

    def remove(self, item : TaskItem , force : bool = False) -> None:
        """Remove *item* from the queue and permanently delete its task record.

        Parameters
        ----------
        force:
            If True, delete even tasks not in an error/killed state.
        """
        self.task_db.del_task(item.id, check=True, force=force)
        self.queue.pop(item.id, None)

    def clear_queue_only(self) -> None:
        """Remove all items from the in-memory queue and its database associations without deleting task records."""
        self.task_db.clear_queue(self.queue_id)
        self.queue.clear()

    def clear(self) -> None:
        """Clear task history after confirming all executions have ended."""
        self.task_db.clear_database()
        self.queue.clear()

    def count(self, status : RunStatus) -> int:
        """Return the number of tasks with the given *status*."""
        return [item.status for item in self.queue.values()].count(status)

    def refresh(self , backend_only : bool = False) -> dict[str, dict[str, Any]]:
        """Pull updates for running and backend-updated tasks from the database.

        Returns True (or a non-empty list) if any task changed status, False (or
        an empty list) otherwise.
        """
        item_ids = self.task_db.get_backend_updated_tasks()
        if not backend_only:
            item_ids += [item.id for item in self.queue.values() if item.is_running]
        if not item_ids:
            return {}
        item_ids = list(set(item_ids))
        changed = {item_id: self.queue[item_id].refresh() for item_id in item_ids if item_id in self.queue}
        if orphan_ids := [item_id for item_id in item_ids if item_id not in self.queue]:
            self.task_db.clear_backend_updated_tasks(orphan_ids)
        return {k : v for k, v in changed.items() if v}

    def sync(self) -> None:
        """sync tasks in record into current queue"""
        self.task_db.sync_queue(self.queue_id)
        self.reload()

    def status_message(self , queue : dict[str, TaskItem] | None = None) -> str:
        """Return a pipe-separated summary string of task status counts.

        Example: ``"Total: 5 | Running: 1 | Complete: 3 | Error: 1"``
        """
        if queue is None:
            queue = self.queue
        status = [item.status for item in queue.values()]
        counts = {
            'total': len(status),
            'running': status.count('running'),
            'complete': status.count('complete'),
            'error': status.count('error')
        }
        msg = ' | '.join([f"{k.title()}: {v}" for k, v in counts.items()])
        return msg

    def source_message(self , queue : dict[str, TaskItem] | None = None) -> str:
        """Return a pipe-separated summary string of task source counts (py/app/bash/other)."""
        if queue is None:
            queue = self.queue
        source = [item.source for item in queue.values()]
        counts = {
            'total': len(source),
            'py': source.count('py'),
            'app': source.count('app'),
            'bash': source.count('bash')
        }
        counts['other'] = 2 * len(source) - sum(counts.values())
        msg = ' | '.join([f"{k.title()}: {v}" for k, v in counts.items()])
        return msg

    def filter(self, status : str | None = None,
               source : str | None = None,
               folder : list[Path] | None = None,
               file : list[Path] | None = None ,
               queue : dict[str, TaskItem] | None = None) -> dict[str, TaskItem]:
        """Return a filtered, sorted copy of the queue.

        Parameters
        ----------
        status:
            Filter by status string (e.g. ``'running'``); ``'all'`` or None skips.
        source:
            Filter by source (``'py'``, ``'app'``, ``'bash'``, ``'other'``).
        folder:
            Keep only tasks whose script resides inside one of these folders.
        file:
            Keep only tasks whose script path is in this exact list.
        queue:
            Alternative queue dict to filter; defaults to ``self.queue``.
        """
        if queue is None:
            queue = self.queue.copy()
        else:
            queue = {k: v for k, v in queue.items()}
        if status and status.lower() != 'all':
            queue = {k: v for k, v in queue.items() if v.status == status.lower()}
        if source:
            if source.lower() == 'all':
                ...
            elif source.lower() == 'other':
                queue = {k: v for k, v in queue.items() if v.source not in ['py', 'bash', 'app']}
            else:
                queue = {k: v for k, v in queue.items() if v.source == source.lower()}
        if folder:
            queue = {k: v for k, v in queue.items() if any(v.path.is_relative_to(f) for f in folder)}
        if file:
            queue = {k: v for k, v in queue.items() if v.path in file}
        return {item.id: item for item in self.sort(queue)}

    def latest_n(self , num : int = 10 , script_key : str | None = None) -> dict[str, TaskItem]:
        """Return the *num* most-recently created tasks, optionally filtered by *script_key*."""
        if script_key is None:
            d = self.queue.copy()
        else:
            d = {k:v for k,v in self.queue.items() if v.script_key == script_key}
        return {item.id: item for item in self.sort(d)[:num]}

    def latest(self , script_key : str | None = None) -> TaskItem | None:
        """Return the single most-recently created task, or None if the queue is empty."""
        d = self.latest_n(1 , script_key)
        if d:
            return list(d.values())[0]
        else:
            return None

    @classmethod
    def sort(
        cls , task_items : dict[str, TaskItem] | list[TaskItem] | Sequence[TaskItem],
        key : str = 'create_time' , reverse : bool = True
    ) -> list[TaskItem]:
        """Sort *task_items* by the given attribute *key*, newest first by default."""
        if isinstance(task_items, dict):
            task_items = list(task_items.values())
        return sorted(task_items, key=lambda x: getattr(x, key), reverse=reverse)
