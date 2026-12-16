"""Task record identity, launch and operator actions."""
from __future__ import annotations
import os , sys , re , time
import sqlite3
import pandas as pd
import psutil
from typing import Any
from dataclasses import dataclass , field , asdict
from datetime import datetime
from pathlib import Path

from src.proj import PATH , Logger , Base
from src.proj.util.functional.parallel import is_main_process
from src.ops.tasks import ScriptCmd

from .contracts import ACTIVE_STATUSES, RunStatus

from typing import TYPE_CHECKING
from .identity import InfoType, RunSource, TimeType, runs_page_url, timestamp

if TYPE_CHECKING:
    from .database import TaskDatabase
    from .queue import TaskQueue

__all__ = ['TaskItem']

@dataclass
class TaskItem:
    """Dataclass representing a single pipeline script execution.

    Attributes
    ----------
    script:
        Absolute path to the script file as a string (no spaces, no ``@``).
    cmd:
        The full command string used to launch the script.
    create_time:
        POSIX timestamp when the task was created.
    status:
        Current lifecycle state: ``'starting'``, ``'running'``, ``'complete'``,
        ``'error'``, or ``'killed'``.
    source:
        How the task was launched: ``'py'`` (direct Python), ``'app'``
        (script runner), or ``'bash'`` (shell).
    pid:
        OS process ID once the subprocess has started.
    start_time, end_time:
        POSIX timestamps for process start and end.
    exit_code:
        Numeric exit code returned by :class:`BackendTaskRecorder`.
    exit_message:
        Human-readable summary from :class:`BackendTaskRecorder`.
    exit_files:
        List of output file paths returned by the script.
    exit_error:
        Traceback or error description on failure.
    task_id:
        Stored execution ID, including any suffix assigned at registration.
    """
    script : str
    cmd : str = ''
    create_time : float = field(default_factory=timestamp)
    status : RunStatus = 'starting'
    source : RunSource | Any = None
    pid : int | None = None
    start_time : float | None = None
    end_time : float | None = None
    exit_code : int | None = None
    exit_message : str | None = None
    exit_files : list[str] | None = None
    exit_error : str | None = None

    task_id : str | None = None

    def __post_init__(self) -> None:
        """Validate fields, normalise ``source``, and initialise transient attributes."""
        assert isinstance(self.script, str) , f'script must be a string, but got {type(self.script)}'
        if self.script:
            assert '@' not in self.script , f'script must not contain @, but got {self.script}'
        self.source = self.source.lower() if self.source else 'py'
        if self.task_id is None:
            self.task_id = self.base_id
        self._task_db = None
        self._queue: TaskQueue | None = None
        self.script_cmd = None
        self._updates_to_sync : dict[str, Any] = {}

    def __eq__(self, other : object) -> bool:
        """Compare by ``id``; also accepts a plain string."""
        if isinstance(other, TaskItem):
            return self.id == other.id
        elif isinstance(other, str):
            return self.id == other
        return False

    def set_task_db(self , task_db : TaskDatabase | None = None) -> TaskItem:
        """Attach a :class:`TaskDatabase` to this item (creates one if not provided). Returns self."""
        from .database import TaskDatabase

        if task_db is not None:
            self._task_db = task_db
        elif self._task_db is None:
            self._task_db = TaskDatabase()
        return self

    def set_queue(self , queue : TaskQueue | None = None) -> TaskItem:
        """Attach a :class:`TaskQueue` to this item (creates one if not provided). Returns self."""
        if queue is not None:
            self._queue = queue
        return self

    def set_script_cmd(self, script: Path, params: dict | None = None, mode: Base.lit.RunScriptMode = 'shell', *, persist: bool = True, **kwargs) -> TaskItem:
        """Build and attach the :class:`ScriptCmd`, persisting the resulting ``cmd`` string. Returns self."""
        self.script_cmd = ScriptCmd(script, params, mode, **kwargs)
        self.cmd = str(self.script_cmd)
        if persist:
            self.update({'cmd': self.cmd}, sync=True)
        return self

    @property
    def task_db(self) -> TaskDatabase:
        """The attached :class:`TaskDatabase`; raises if not yet set."""
        assert self._task_db is not None , 'task_db is not set'
        return self._task_db

    @property
    def queue(self) -> TaskQueue | None:
        """The attached :class:`TaskQueue` or None"""
        return self._queue

    @property
    def path(self) -> Path:
        """The script path as a :class:`~pathlib.Path` object."""
        return Path(self.script)

    @property
    def relative(self) -> Path:
        """Script path relative to the project scripts root (``PATH.scpt``)."""
        return self.absolute.relative_to(PATH.scpt)

    @property
    def absolute(self) -> Path:
        """Absolute path, resolving cross-machine path differences via the ``scripts`` segment."""
        abs_path = self.path.absolute()
        if abs_path.is_relative_to(PATH.scpt):
            return abs_path
        else:
            return PATH.scpt.joinpath(str(abs_path).split('scripts' , 1)[-1].replace('\\', '/').removeprefix('/'))

    @property
    def stem(self) -> str:
        """Human-readable script name: underscores replaced with spaces, Title Case."""
        return self.path.stem.replace('_', ' ').title()

    @property
    def time_id(self) -> int:
        """Integer POSIX timestamp used as the unique time component of ``id``."""
        return int(self.create_time)

    @property
    def base_id(self) -> str:
        """Return the script and creation second used when reserving a new ID."""
        return f"{self.relative}@{self.time_id}" if self.script else ''

    @property
    def id(self) -> str:
        """Return the persisted execution ID."""
        return self.task_id or ''

    @property
    def format_path(self) -> str:
        """Human-readable breadcrumb path, e.g. ``'Data > Train Data'``."""
        return ' > '.join(re.sub(r'^\d+ ', '', p).title()
                          for p in Path(self.script_key.replace('_', ' ')).with_suffix('').parts)

    def belong_to(self , script_runner : Any) -> bool:
        """Return True if this task was launched from *script_runner*'s script."""
        return self.script == str(script_runner.script)

    def time_str(self , time_type : TimeType = 'create' , format : str = '%Y-%m-%d %H:%M:%S') -> str:
        """Return a formatted datetime string for the given time type.

        Returns ``'N/A'`` on conversion failure.
        """
        try:
            if time_type == 'create':
                return datetime.fromtimestamp(self.create_time).strftime(format)
            elif time_type == 'start':
                return datetime.fromtimestamp(self.start_time or self.create_time).strftime(format)
            elif time_type == 'end':
                return datetime.fromtimestamp(self.end_time or self.create_time).strftime(format)
        except (ValueError , TypeError):
            Logger.error(f'{time_type} time is not a number: {self.create_time}')
            return 'N/A'

    @property
    def script_key(self) -> str:
        """Unique string key matching :attr:`ScriptRunner.script_key`."""
        return self.relative.as_posix()

    @property
    def page_url(self) -> str:
        """Streamlit page URL for this task's script detail page."""
        return runs_page_url(self.script_key)

    @classmethod
    def create(cls, script : Base.strPath | None = None , task_db : TaskDatabase | None = None , source : RunSource | None = None ,
               queue : TaskQueue | bool | None = None, *, fingerprint: str | None = None) -> TaskItem:
        """Factory: create and persist a new :class:`TaskItem`.

        Parameters
        ----------
        script:
            Path to the script file.  If None, the running ``__main__`` file is
            used (useful when called from inside a backend script).
        task_db:
            Shared database; a new one is created if omitted.
        source:
            Launch origin (``'py'``, ``'bash'``, or ``'app'``).
        queue:
            A :class:`TaskQueue` to register the item with, True to use the
            active queue, or None to skip queue registration.
        """
        from .queue import TaskQueue

        if script is None:
            if not is_main_process():
                item = cls('__mp_worker__' , cmd = '' , status = 'running' , start_time = timestamp() , source = source)
                item.set_task_db(task_db)
                return item
            try:
                script = sys.modules['__main__'].__file__
                assert script , 'script is not found'
                script = os.path.abspath(script)
                cmd = ' '.join(sys.argv)
                item = cls(str(script), cmd = cmd , status = 'running' , start_time = timestamp() , source = source)
            except AttributeError as e:
                Logger.error(f'script is not found: {e}')
                return cls('', source = source)
        else:
            item = cls(str(script) , source = source)
        item.set_task_db(queue.task_db if isinstance(queue, TaskQueue) else task_db)
        return item.register(queue, fingerprint=fingerprint)

    def register(self, queue: TaskQueue | bool | None = None, *, fingerprint: str | None = None) -> TaskItem:
        """Persist this execution and its queue link before updating the UI cache."""
        from .queue import TaskQueue

        if isinstance(queue, TaskQueue):
            self.set_task_db(queue.task_db)
            self.task_db.new_task(self, queue_id=queue.queue_id, fingerprint=fingerprint)
            self.set_queue(queue)
            queue._remember(self)
        else:
            self.set_task_db()
            queue_id = self.task_db.active_queue() if queue else None
            self.task_db.new_task(self, queue_id=queue_id, fingerprint=fingerprint)
        return self

    @classmethod
    def preview_cmd(cls , script : Base.strPath | None = None ,
                    source : RunSource | None = None ,
                    mode: Base.lit.RunScriptMode = 'shell' ,
                    **kwargs) -> str:
        """Build a copyable command whose recorder can register a new execution."""
        item = cls(str(script), source=source)
        kwargs.pop('task_id', None)
        return str(ScriptCmd(item.script, kwargs | {'source': item.source}, mode))

    @classmethod
    def load(cls , task_id: str , task_db : TaskDatabase | None = None) -> TaskItem:
        """Load a persisted :class:`TaskItem` from the database by *task_id*."""
        from .database import TaskDatabase

        task_db = task_db or TaskDatabase()
        item = task_db.get_task(task_id)
        assert item is not None , f'Task {task_id} not found'
        item.set_task_db(task_db)
        return item

    def refresh(self) -> dict[str, Any]:
        """Refresh through the same termination rules used by Watchdog."""
        if not self.id:
            return {}
        changed = self.reload()
        if self.is_running:
            self.task_db.reconcile_stopped_tasks(task_id=self.id)
            changed.update(self.reload())
        if 'status' in changed:
            new_status = changed['status']
            Logger.only_once(f"Task {self.id} status [{new_status.upper()}]", object=self,
                             mark=f'status_{new_status}', printer='info')
            if new_status == 'error' and 'exit_error' in changed:
                Logger.stdout(f"exit_error : {changed['exit_error']}", color='lightred', indent=1)
            if changed.get('exit_files'):
                Logger.stdout(f"exit_files : {changed['exit_files']}", indent=1)
        return changed

    def check_killed(self) -> bool:
        """Reconcile the persisted execution and report an observed abnormal exit."""
        self.refresh()
        return self.is_killed

    def wait_until_running(self , * , refresh_interval : int = 1 , refresh_all_interval : int = 5 , starting_timeout : int = 20):
        """wait for running"""
        from .queue import TaskQueue

        assert refresh_all_interval % refresh_interval == 0 , f'refresh_all_interval must be a multiple of refresh_interval'
        assert refresh_all_interval > 0 and refresh_interval > 0 , f'refresh_all_interval and refresh_interval must be greater than 0'
        if not self.is_starting:
            return True
        refresh_time = 0
        while self.is_starting:
            if refresh_time >= starting_timeout:
                Logger.error(f'Script {self.script} running timeout! Still starting')
                self.update({
                    'status': 'error' , 'end_time': datetime.now().timestamp() ,
                    'exit_code': 1 ,
                    'exit_error': f'Script {self.script} running timeout! Still starting'} , sync = True)
                return False
            self.refresh()
            if refresh_time % refresh_all_interval == 0:
                if self.queue is not None:
                    self.queue.refresh(backend_only = True)
                elif TaskQueue._instance is not None:
                    TaskQueue._instance.refresh(backend_only = True)
            time.sleep(refresh_interval)
            refresh_time += refresh_interval
        return True

    def wait_until_completion(self , refresh_interval : int = 1 , refresh_all_interval : int = 5 , starting_timeout : int = 20):
        """wait for complete"""
        from .queue import TaskQueue

        if not self.is_running:
            return True
        refresh_time = 0
        while self.is_running:
            self.refresh()
            if refresh_time % refresh_all_interval == 0:
                if self.queue is not None:
                    self.queue.refresh(backend_only = True)
                elif TaskQueue._instance is not None:
                    TaskQueue._instance.refresh(backend_only = True)
            time.sleep(refresh_interval)
            refresh_time += refresh_interval
        return True

    def get_crash_protector(self) -> list[Base.strPath]:
        """Return paths of crash-protector marker files matching this task's ID."""
        if self.task_id is None:
            return []
        long_suffix = '.' + self.task_id.replace('/', '_') + '.'
        crashed_paths = [str(path) for path in PATH.runtime.joinpath('crash_protector').glob('*.md')]
        return [path for path in crashed_paths if long_suffix in path]

    def to_dict(self) -> dict[str, Any]:
        """Serialise this item to a dict, omitting None fields."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def dump(self) -> None:
        """Insert a new execution, preserving any row with the same ID."""
        self.task_db.new_task(self)

    def reload(self) -> dict[str, Any]:
        """reload task item status from database, return changed items"""
        if self.task_db.is_backend_updated(self.id):
            self.task_db.del_backend_updated_task(self.id)
        new_task = self.task_db.get_task(self.id)
        if new_task is None:
            return {}
        changed = {key: value for key, value in asdict(new_task).items() if value != getattr(self, key)}
        if changed:
            for key, value in changed.items():
                setattr(self, key, value)
            if 'status' in changed:
                changed = {'status' : changed['status']} | {k: v for k, v in changed.items() if k != 'status'}
            for k, v in changed.items():
                if k.endswith('_time'):
                    assert v is None or isinstance(v, float) , f'{k} must be a float, but got {type(v)}'
                    changed[k] = f'{v} ({datetime.fromtimestamp(v).strftime('%Y-%m-%d %H:%M:%S')})' if v else 'None'
        return changed

    def sync(self) -> None:
        """Flush any pending in-memory updates to the database."""
        if self._updates_to_sync:
            self.task_db.update_task(self.id , **self._updates_to_sync)
            self._updates_to_sync = {}

    def update(self, updates : dict[str, Any] | None = None , sync : bool = False) -> None:
        """Apply *updates* to this item's attributes and optionally persist to the database.

        Parameters
        ----------
        updates:
            Dict of attribute-name → new-value pairs.
        sync:
            If True, immediately flush to the database via :meth:`sync`.
        """
        if updates is None:
            return
        [setattr(self, k, v) for k, v in updates.items()]
        self._updates_to_sync = self._updates_to_sync | updates
        if sync:
            self.sync()

    def kill(self) -> bool:
        """Stop a verified ordinary execution through the operator-stop service."""
        from src.ops.scheduling.operator_stop import stop_recorded_task

        current = self.task_db.get_task(self.id)
        if (current is None or not current.is_running or current.pid != self.pid
                or current.pid is None or current.start_time is None):
            return False
        try:
            created = psutil.Process(current.pid).create_time()
            if created > current.start_time:
                self.refresh()
                return False
            stop_recorded_task(self.task_db, self.id, current.pid, created, origin='Learndl Interactive')
        except (psutil.Error, OSError, sqlite3.Error, ValueError):
            return False
        self.reload()
        return True

    @classmethod
    def status_icon(cls , status : RunStatus , tag : bool = False) -> str:
        """Return a Material icon string for *status*, optionally wrapped in a colour badge."""
        if status in ['running', 'starting']:
            icon , color = ':material/arrow_forward_ios:' , 'blue'
        elif status == 'complete':
            icon , color = ':material/check:' , 'green'
        elif status == 'error':
            icon , color = ':material/close:' , 'red'
        elif status == 'killed':
            icon , color = ':material/cancel:' , 'violet'
        elif status == 'skipped':
            icon, color = ':material/skip_next:', 'gray'
        elif status == 'paused':
            icon , color = ':material/pause:' , 'orange'
        else:
            raise ValueError(f"Invalid status: {status}")
        return f":{color}-badge[{icon}]" if tag else icon

    @property
    def status_state(self):
        if self.is_running:
            return 'running'
        elif self.is_complete or self.status in ('paused', 'skipped'):
            return 'complete'
        elif self.is_error or self.is_killed:
            return 'error'
        else:
            raise ValueError(f"Invalid status: {self.status}")

    @property
    def status_title(self) -> str:
        """Human-readable title for the current status (e.g. ``'Running'``, ``'Complete'``)."""
        if self.is_running:
            return 'Running'
        elif self.is_complete:
            return 'Complete'
        elif self.is_error:
            return 'Error'
        elif self.is_killed:
            return 'Killed'
        elif self.status == 'skipped':
            return 'Skipped'
        elif self.status == 'paused':
            return 'Paused'
        else:
            raise ValueError(f"Invalid status: {self.status}")

    @property
    def status_color(self) -> str:
        """Streamlit badge colour name for the current status."""
        if self.is_running:
            return 'blue'
        elif self.is_complete:
            return 'green'
        elif self.is_error:
            return 'red'
        elif self.is_killed:
            return 'violet'
        elif self.status == 'skipped':
            return 'gray'
        elif self.status == 'paused':
            return 'orange'
        else:
            raise ValueError(f"Invalid status: {self.status}")

    @property
    def is_complete(self) -> bool:
        """True when status is ``'complete'``."""
        return self.status == 'complete'

    @property
    def is_error(self) -> bool:
        """True when status is ``'error'``."""
        return self.status == 'error'

    @property
    def is_killed(self) -> bool:
        """True when status is ``'killed'``."""
        return self.status == 'killed'

    @property
    def is_running(self) -> bool:
        """True when status is ``'running'`` or ``'starting'``."""
        return self.status in ACTIVE_STATUSES

    @property
    def is_starting(self) -> bool:
        """True when status is ``'starting'``."""
        return self.status == 'starting'

    @property
    def plain_icon(self) -> str:
        """Unicode emoji icon for the current status (suitable for plain-text output)."""
        if self.is_running:
            icon = '🔵'
        elif self.is_complete:
            icon = '✅'
        elif self.is_error:
            icon = '❌'
        elif self.is_killed:
            icon = '💀'
        elif self.status == 'skipped':
            icon = '⏭'
        elif self.status == 'paused':
            icon = '⏸'
        else:
            raise ValueError(f"Invalid status: {self.status}")
        return icon

    @property
    def icon(self) -> str:
        """Material icon string for the current status (without badge)."""
        return self.status_icon(self.status)

    @property
    def tag_icon(self) -> str:
        """Material icon string wrapped in a colour badge for the current status."""
        return self.status_icon(self.status , tag = True)

    @property
    def duration(self) -> float:
        """Elapsed seconds between start (or create) time and end (or now)."""
        start_time = self.start_time or self.create_time
        end_time = self.end_time or timestamp()
        try:
            return end_time - start_time
        except (ValueError , TypeError):
            Logger.error(f'duration is not a number: {end_time} - {start_time}')
            return 0

    @property
    def duration_str(self) -> str:
        """Human-readable duration string (e.g. ``'1m 23s'``)."""
        return Base.Elapsed(self.duration).fmtstr if self.duration > 0 else 'N/A'

    @property
    def running_str(self) -> str:
        """Streamlit-flavoured markdown summary line for display while the task is running."""
        return f"Script ***{self.format_path} @{self.time_id}*** :gray-badge[Create {self.time_str()}] :orange-badge[Source {self.source.title()}] :violet-badge[PID {self.pid}]"

    def button_str_short(self) -> str:
        """Short label used for task selector buttons (path + HH:MM:SS)."""
        return f"{self.format_path} ({self.time_str(format = '%H:%M:%S')})"

    def button_str_long(self , index : int | None = None , plain_text : bool = False) -> str:
        """Full label used for task history expanders, with status badge and source tag.

        Parameters
        ----------
        index:
            Optional 1-based index prepended to the label.
        plain_text:
            If True, return ASCII-only text (no Streamlit markdown).
        """
        if plain_text:
            if index is not None:
                s = [f"{index}." , self.plain_icon, "."]
            else:
                s = [self.plain_icon, "."]
            s += [f"{self.format_path}" ,
                  f"--Create {self.time_str()}" ,
                  f"--Status {self.status.title()}" ,
                  f"--Source {self.source.title()}"]
        else:
            s = [f"{self.tag_icon}"]
            if index is not None:
                s += [f"{index: <2}."]
            s.append(f"{self.format_path}")
            s.append(f":gray-badge[Create {self.time_str()}]")
            s.append(f":{self.status_color}-badge[Status {self.status.title()}]")
            s.append(f":orange-badge[Source {self.source.title()}]")
        return " ".join(s)

    def button_help_text(self) -> str:
        """Return a single-line tooltip string with full task metadata."""
        return ' | '.join([f"ID: {self.id}" ,
                           f"PID: {self.pid}" ,
                           f"Beg: {self.time_str('start')}" ,
                           f"End: {self.time_str('end')}" ,
                           f"Dur: {self.duration_str}" ,
                           f"Exit Code: {self.exit_code}"])

    def info_list(
        self , info_type : InfoType = 'all' , sep_exit_files : bool = True
    ) -> list[tuple[str, str]]:
        """Return a list of ``(label, value)`` pairs describing this task.

        Parameters
        ----------
        info_type:
            Which group of fields to include: ``'enter'`` (ID, script, PID,
            timing), ``'exit'`` (exit code/message/files), or ``'all'`` (both).
        sep_exit_files:
            If True, each exit file gets its own row; otherwise they are joined.
        """
        self.refresh()
        enter_info : list[tuple[str, str]] = []
        if info_type in ['all' , 'enter']:
            enter_info.append(('Item ID', self.id))
            enter_info.append(('Source', self.source))
            enter_info.append(('Script Path', str(self.absolute)))
            enter_info.append(('PID', str(self.pid) if self.pid else 'N/A'))
            enter_info.append(('Create Time', self.time_str('create')))
            enter_info.append(('Start Time', self.time_str('start')))
            enter_info.append(('End Time', self.time_str('end')))
            enter_info.append(('Base.Duration', self.duration_str))
            enter_info.append(('Status', self.status))
        exit_info : list[tuple[str, str]] = []
        if info_type in ['all' , 'exit']:
            if self.exit_code is not None:
                exit_info.append(('Exit Code', f'{self.exit_code}'))
            if self.exit_error is not None:
                exit_info.append(('Exit Error', f'{self.exit_error}'))
            if self.exit_message:
                exit_info.append(('Exit Message', f'{self.exit_message}'))
            if self.exit_files:
                if sep_exit_files:
                    for i , file in enumerate(self.exit_files):
                        path = Path(file).absolute()
                        if path.is_relative_to(PATH.scpt):
                            path = path.relative_to(PATH.scpt)
                        exit_info.append((f'Exit File ({i})', f'{path}'))
                else:
                    exit_info.append(('Exit Files', '\n'.join(self.exit_files)))
        return enter_info + exit_info

    def dataframe(self , info_type : InfoType = 'all') -> pd.DataFrame:
        """Return task metadata as a two-column DataFrame (Item / Value)."""
        data_list = self.info_list(info_type = info_type)
        df = pd.DataFrame(data_list , columns = pd.Index(['Item', 'Value']))
        return df

    def run_script(self , as_workspace: str | None = None , from_workspace: str | None = None) -> TaskItem:
        """Launch the script. Its recorder owns the PID and the transition to running.

        Parameters
        ----------
        as_workspace, from_workspace:
            Forwarded to :meth:`ScriptCmd.run` for workspace-switching support.

        Returns self.
        """
        assert self.script_cmd is not None , 'script cmd is not set'
        try:
            self.script_cmd.run(as_workspace=as_workspace, from_workspace=from_workspace)
        except Exception as e:
            self.update({'status': 'error', 'exit_error': str(e), 'end_time': timestamp()} , sync = True)
            Logger.print_exc(e)
            raise
        return self
