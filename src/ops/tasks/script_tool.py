"""Decorator to expose callables as named pipeline tasks with locking and default kwargs."""
from __future__ import annotations
import inspect , os , sys
from pathlib import Path

from functools import wraps
from contextvars import ContextVar
from typing import Any , Literal , TypeAlias
from collections.abc import Callable

from src.proj.env import PATH
from src.proj.log import Logger

SourceMode : TypeAlias = Literal['script' , 'api']

__all__ = ['ScriptTool']

def _get_default_args(func):
    """get default args of a function"""
    sig = inspect.signature(func)
    return {
        k: v.default
        for k, v in sig.parameters.items()
        if v.default is not inspect.Parameter.empty
    }

def _get_caller_path(depth : int = 2):
    """get the directory of the caller function"""
    frame = inspect.currentframe()
    path = None
    try:
        assert frame is not None , 'frame is not None'
        caller_frame = frame
        for _ in range(depth):
            caller_frame = getattr(caller_frame , 'f_back')
        assert caller_frame is not None , 'caller_frame is not None'
        caller_info = inspect.getframeinfo(caller_frame)
        path = Path(caller_info.filename).absolute()
    except Exception as e:
        Logger.warning(f'get caller directory failed: {e}')
    finally:
        del frame
    return path


def _resolve_script_header_path(depth: int = 2) -> Path | None:
    """Resolve pipeline script path for YAML header metadata (email, mode, …)."""
    main_file = getattr(sys.modules.get('__main__'), '__file__', None)
    if main_file:
        try:
            path = Path(main_file).resolve()
            if path.suffix == '.py' and path.is_relative_to(PATH.scpt.resolve()):
                return path
        except (ValueError, OSError):
            pass
    caller = _get_caller_path(depth)
    return caller if caller is not None else None

class ScriptTool:
    """
    Tool to wrap script to be used as a task by a pipeline entry point
    example:
        @ScriptTool('example_task')
        def example_task(port_name : str , **kwargs):
            Logger.stdout(port_name)

        # equivalent to:
        @BackendTaskRecorder(txt = 'Bye, World!' , email = 0)
        @ScriptLockMultiple('example_task' , lock_num = 2 , timeout = 2)
        @AutoRunTask('example_task' , '@port_name')
        def example_task(port_name : str , **kwargs):
            Logger.stdout(port_name)
    """
    def __init__(
        self , 
        task_name : str , 
        task_key : str | Any | None = None , 
        forfeit_if_done : bool = False ,
        lock_name : str | None = None ,
        lock_num : int = 1 , 
        lock_timeout : int = 60 , 
        markdown_catcher : bool = False ,
        verbosity : int | None = None ,
        source_mode : SourceMode = 'script' ,
        interaction : dict[str, Any] | None = None ,
        mail_sync: bool | None = None,
        own_admission: bool = False,
        **kwargs
    ):  
        self.task_name = task_name
        self.task_key = task_key
        self.lock_name = lock_name
        self.source_mode = source_mode
        self.interaction = interaction
        self._email = kwargs.pop('email', None)
        self._recorder_kwargs = kwargs
        self._execution_id: ContextVar[str] = ContextVar('script_tool_execution_id', default='')
        self._forfeit_if_done = forfeit_if_done
        self._markdown_catcher = markdown_catcher
        self._verbosity = verbosity
        self._mail_sync = mail_sync
        self._own_admission = own_admission

        ln , lt = lock_num , lock_timeout
        if source_mode == 'api' and interaction:
            if 'lock_num' in interaction:
                ln = int(interaction['lock_num'])
            if interaction.get('lock_timeout') is not None:
                lt = int(interaction['lock_timeout'])
        self._lock_num = ln
        self._lock_timeout = lt

        os.chdir(str(PATH.main))

    def _new_backend_recorder(self):
        from src.ops.tasks import BackendTaskRecorder

        return BackendTaskRecorder(**self._recorder_kwargs)

    @property
    def script_lock(self):
        """Create a lock context that owns only this invocation’s handles."""
        from src.proj.util.script.script_lock import ScriptLockMultiple
        return ScriptLockMultiple(self.lock_name or self.task_name , self._lock_num , self._lock_timeout)

    def _new_autorun_task(self, task_id: str):
        from src.ops.tasks.autorun import AutoRunTask

        return AutoRunTask(
            self.task_name, self.task_key, self._forfeit_if_done, self._verbosity,
            task_id=task_id, markdown_catcher=self._markdown_catcher,
        )

    def __call__(self , func : Callable):
        assert callable(func), 'func must be a callable'

        from src.shared.signature import filter_kwargs_explicit_only
        sig = inspect.signature(func)
        @wraps(func)
        def inner(*args: Any , **kwargs: Any) -> Any:
            """Strip ``email`` / ``task_id`` / etc. so ``AutoRunTask`` metadata never reaches API callables."""
            return func(*args , **filter_kwargs_explicit_only(sig , kwargs))

        @wraps(func)
        def admitted(*args , **kwargs):
            from src.proj.util.functional.parallel import is_main_process
            if not is_main_process():
                return inner(*args , **kwargs)
            options = _get_default_args(func)
            email = self._email if self._email is not None else options.get('email')
            archive = self._mail_sync
            if self.source_mode == 'api':
                schema = self.interaction
                if schema:
                    archive = schema.get('mail_sync', archive)
                    email = schema.get('email', email)
                email = bool(email)
            elif (path := _resolve_script_header_path()) is not None:
                from src.ops.tasks import ScriptHeader
                header = ScriptHeader.read_from_file(path)
                if header.mail_sync is not None:
                    archive = header.mail_sync
                if email is None:
                    email = header.email
            options['mail_sync'] = archive
            if email is not None:
                options['email'] = email
            recorder = self._new_backend_recorder()
            received = recorder.effective_kwargs(kwargs)
            bound = sig.bind(*args, **filter_kwargs_explicit_only(sig, received))
            bound.apply_defaults()
            # ScriptRunner collects only explicit parameters. bind() also inserts
            # empty variadic containers, which are not part of the business input.
            recorder.resolve_task_id(filter_kwargs_explicit_only(sig, bound.arguments))
            autorun = self._new_autorun_task(recorder.task_id)
            autorun.kwargs = options | kwargs
            from src.ops.scheduling.runner import inherited_lock
            task_func = autorun(inner)
            if not inherited_lock(self.lock_name or self.task_name):
                task_func = self.script_lock(task_func)
            token = self._execution_id.set(recorder.task_id)
            try:
                return recorder(task_func)(*args, **kwargs)
            finally:
                self._execution_id.reset(token)

        @wraps(func)
        def wrapper(*args, **kwargs):
            from src.proj.util.functional.parallel import is_main_process
            if not is_main_process():
                return inner(*args, **kwargs)
            from src.ops.scheduling.maintenance_gate import script_permit
            from src.ops.scheduling.data_maintenance import priority_scope
            from src.ops.scheduling.runner import inherited_lock
            from contextlib import nullcontext
            scope = nullcontext() if inherited_lock(self.lock_name or self.task_name) else priority_scope(self.task_name)
            if self._own_admission:
                return admitted(*args, **kwargs)
            with scope, script_permit():
                return admitted(*args, **kwargs)
        return wrapper

    def __repr__(self):
        return f'ScriptTool(task_name={self.task_name},task_key={self.task_key},lock_name={self.lock_name})'

    @property
    def task_id(self) -> str:
        """Return this invocation's task ID while it is running."""
        return self._execution_id.get()
