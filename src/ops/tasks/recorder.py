"""
Record script lifecycle and completion for task management.

Provides :class:`BackendTaskRecorder`, a decorator / context-manager that wraps
a script's ``main`` function so it reports lifecycle events (start, PID, exit
code, output files, errors) back to :class:`~src.ops.tasks.task.TaskDatabase`.
"""
from __future__ import annotations
import os  , traceback , ast
import inspect

from functools import wraps
from typing import Any
from collections.abc import Callable, Mapping
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime

from src.ops.tasks.arguments import argparse_dict
from src.proj.util.functional.parallel import is_main_process
from .identity import submission_fingerprint
from .task import TaskItem , TaskDatabase

__all__ = ['BackendTaskRecorder']

class BackendTaskRecorder:
    """
    Record a script main function as a pipeline task.
    use BackendTaskRecorder to record task, take acceptable return as exit message
    params will be passed to the warpped function as kwargs, example:
        @BackendTaskRecorder(x = 1)
        def test(x : int , **kwargs):
            return 'yes' , Path('test.txt') , Path('test.csv')
            return BackendTaskRecorder.ExitMessage(message = 'yes' , files = ['test.txt' , 'test.csv'])
            return {'message' : 'yes' , 'files' : ['test.txt' , 'test.csv']}

    track:
        if True, will track the task and update the task status in the _page_files anyway
        if False, will only track the task if task_id is passed through the kwargs or argparse
    kwargs params:
        will passed to the task as kwargs , except for task_id and running_status (will be used by the recorder)
        task_id:
            will be used to identify the task
        running_status:
            pid , status , end_time , exit_code , exit_error , exit_message , exit_files
    return:
        will be used as exit message of the task
        - None
        - ExitMessage
        - str
        - Path
        - tuple of 2 elements (message , list of files)
        - tuple of n elements (str as message , Path as file)
        - list of str (as message) or Path (as file)
        - dict of key-value pairs (message , files , code , error)
        - AutoRunTask object
        - any other type (converted to str)
    """
    def __init__(self , *, parse_cli: bool = True, **kwargs) -> None:
        """Store kwargs; ``parse_cli=False`` isolates programmatic callers from argv.

        Task DB registration happens in :meth:`resolve_task_id` / :meth:`__enter__`.
        """
        parsed_kwargs = self.parse_kwargs(kwargs) if parse_cli else dict(kwargs)
        task_id : str | None = parsed_kwargs.pop('task_id' , None)
        self._task_id = task_id or ''
        self._claim_pending = parse_cli and bool(task_id)
        self._pending_source = parsed_kwargs.get('source' , None)
        self.task_db : TaskDatabase | None = None
        self.update_msg : dict[str , Any] = {}
        self.exit_msg = self.ExitMessage()
        self.params = parsed_kwargs
        if 'email' in self.params:
            self.params['email'] = bool(self.params['email'])

    def resolve_task_id(self, effective: Mapping[str, object] | None = None):
        """Register a direct launch or reuse the ID assigned before spawning this process."""
        if not self._task_id and is_main_process():
            self.task_db = TaskDatabase()
            fingerprint = submission_fingerprint(self.params if effective is None else effective)
            task_item = TaskItem.create(
                None, self.task_db, source=self._pending_source, queue=True, fingerprint=fingerprint,
            )
            self._task_id = task_item.id
        return self

    def effective_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Apply the effective parameter precedence shared by recording and execution."""
        return kwargs | self.params if os.environ.get('LEARNDL_AUTOFIX_ID') else self.params | kwargs

    def __repr__(self) -> str:
        """Return a human-readable representation of the recorder."""
        return f'BackendTaskRecorder(task_id = {self.task_id})'

    def __call__(self , func : Callable) -> Callable:
        """Decorate *func* so it runs inside this recorder's context manager."""
        signature = inspect.signature(func)
        @wraps(func)
        def wrapper(*args , **kwargs):
            params = self.effective_kwargs(kwargs)
            if not self.task_id:
                bound = signature.bind(*args, **params)
                bound.apply_defaults()
                self.resolve_task_id(bound.arguments)
            with self:
                ret = func(*args, **params)
                self._func_return(ret)
            return ret
        return wrapper

    def __getitem__(self , key : str) -> Any:
        """Get a recorded value by key (task_id, update_msg fields, or params)."""
        if key == 'task_id':
            return self.task_id
        elif key in self.update_msg:
            return self.update_msg[key]
        else:
            return self.params.get(key , None)

    def __setitem__(self , key : str , value : Any) -> None:
        """Set a recorded value by key (update_msg fields or params; task_id is read-only)."""
        if key == 'task_id':
            raise ValueError('task_id is read only')
        elif key in self.update_msg:
            self.update_msg[key] = value
        else:
            self.params[key] = value

    @staticmethod
    def parse_kwargs(kwargs : dict[str , Any]) -> dict[str , Any]:
        """Coerce CLI-style string values ('True', 'None', '42') to their Python equivalents."""
        if os.environ.get('LEARNDL_AUTOFIX_ID'):
            from src.ops.scheduling.maintenance_gate import sandbox_request
            request = sandbox_request()
            if not isinstance(request, dict):
                raise RuntimeError('Invalid autofix execution context')
            # Preserve YAML types exactly (e.g. the string 'True' stays text).
            return dict(kwargs) | request['params'] | {'source': 'autofix', 'email': True}
        return {key: BackendTaskRecorder.coerce_argument(value) for key, value in argparse_dict(**kwargs).items()}

    @staticmethod
    def coerce_argument(value: Any) -> Any:
        """Convert a command argument using the same rules as the script recorder."""
        if not isinstance(value, str):
            return value
        try:
            # Preserve explicit quoted strings, even when the text is "True" or "None".
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            match value.lower():
                case 'true':
                    return True
                case 'false':
                    return False
                case 'null' | 'none':
                    return None
            return value

    @property
    def task_id(self) -> str:
        """task_id : script_name@time_id"""
        return self._task_id

    def __enter__(self) -> BackendTaskRecorder:
        """Enter the recording context; returns self."""
        self.update_msg.clear()
        self.exit_msg = self.ExitMessage()
        self.resolve_task_id()
        if not self._task_id:
            return self
        if self.task_db is None:
            self.task_db = TaskDatabase()
        start_time = datetime.now().timestamp()
        pid = os.getpid()
        if os.environ.get('LEARNDL_AUTOFIX_ID'):
            from src.ops.scheduling.maintenance_gate import sandbox_request
            sandbox_request()
            pid = int(os.environ['LEARNDL_AUTOFIX_HOST_PID'])
        self.task_db.record_start(self.task_id, pid=pid, start_time=start_time, claim=self._claim_pending)
        if os.getenv('LEARNDL_MANAGED_RUN'):
            from src.ops.scheduling.run_store import register_task
            register_task(self.task_id)
        return self

    def __exit__(self , exc_type : type[BaseException] | None , exc_value : BaseException | None , exc_traceback : Any) -> None:
        """Persist final task status and exit metadata to the database on context exit."""
        if not self._task_id or self.task_db is None:
            return
        self.update_msg['end_time'] = datetime.now().timestamp()
        from src.ops.scheduling.training_maintenance import TrainingPaused

        if exc_type is None:
            if self.exit_msg.paused:
                self.update_msg['status'] = 'paused'
            elif self.exit_msg.code:
                self.update_msg['status'] = 'error'
            else:
                self.update_msg['status'] = 'skipped' if self.exit_msg.skipped else 'complete'
        elif isinstance(exc_value, TrainingPaused):
            self.update_msg['status'] = 'paused'
            self.update_msg['exit_message'] = str(exc_value)
        else:
            self.update_msg['status'] = 'error'
            self.update_msg['exit_code'] = 1
            self.update_msg['exit_message'] = str(exc_value)
            self.update_msg['exit_error'] = ''.join(traceback.format_exception(exc_type, exc_value, exc_traceback))
        self.task_db.persist_completion(self.task_id, **self.update_msg)

    @dataclass(slots = True)
    class ExitMessage:
        """
        can use ExitMessage.from_return(ret) to convert return to ExitMessage
        ret can be of variaous form
        """
        message : str | None = None
        files : list[Any] | None = None
        code : int = 0
        error : str | None = None
        skipped: bool = False
        paused: bool = False

        @classmethod
        def from_return(cls , ret : Any | None = None) -> BackendTaskRecorder.ExitMessage:
            """Convert a raw function return value to a normalised ExitMessage.

            Handles: None, str, Path, 2-tuple ``(message, files-list)``, n-tuple,
            list, dict, AutoRunTask, and arbitrary objects (via ``str()``).
            """
            from src.ops.tasks.autorun import AutoRunTask
            if ret is None:
                return cls()
            elif isinstance(ret , cls):
                return ret
            elif isinstance(ret , str):
                return cls(message = ret)
            elif isinstance(ret , Path):
                return cls(files = [str(ret)])
            elif isinstance(ret , tuple):
                if len(ret) == 2 and isinstance(ret[0] , str) and isinstance(ret[1] , list):
                    return cls(message = ret[0] , files = [str(x) for x in ret[1]])
                else:
                    message = []
                    files = []
                    for x in ret:
                        if isinstance(x , Path):
                            files.append(str(x))
                        else:
                            message.append(str(x))
                    return cls(message = '\n'.join(message) , files = files)
            elif isinstance(ret , list):
                if not ret:
                    return cls()
                elif isinstance(ret[0] , Path):
                    return cls(files = [str(x) for x in ret])
                else:
                    return cls(message = '\n'.join(ret))
            elif isinstance(ret , dict):
                return cls(**{k:v for k,v in ret.items() if k in cls.__slots__ and k != 'paused'})
            elif isinstance(ret , AutoRunTask):
                return cls(message = ret.exit_message , files = ret.exit_files ,
                           code = ret.exit_code, error = ret.error_message,
                           skipped=ret.execution_status == 'Skipped', paused=ret.execution_status == 'Paused')
            else:
                return cls(message = str(ret))

    def _func_return(self , func_return : Any | None = None) -> None:
        """Extract exit metadata from the wrapped function's return value into update_msg."""
        if not self._task_id:
            return
        from src.ops.tasks.autorun import AutoRunTask

        exit_msg = self.ExitMessage.from_return(func_return)
        self.exit_msg = exit_msg
        autorun = isinstance(func_return, AutoRunTask)
        if exit_msg.message or autorun:
            self.update_msg['exit_message'] = exit_msg.message or None
        if exit_msg.files:
            self.update_msg['exit_files'] = [str(f) for f in exit_msg.files]
        if exit_msg.code or autorun:
            self.update_msg['exit_code'] = exit_msg.code
        if exit_msg.error or autorun:
            self.update_msg['exit_error'] = exit_msg.error or None
