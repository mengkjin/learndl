"""Decorator to expose callables as named Streamlit tasks with locking and default kwargs."""
from __future__ import annotations
import inspect , os , sys
from pathlib import Path

from functools import wraps , cached_property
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
    Tool to wrap script to be used as a task in streamlit project
    example:
        @ScriptTool('test_streamlit')
        def test_streamlit(port_name : str , **kwargs):
            Logger.stdout(port_name)

        # equivalent to:
        @BackendTaskRecorder(txt = 'Bye, World!' , email = 0)
        @ScriptLockMultiple('test_streamlit' , lock_num = 2 , timeout = 2)
        @AutoRunTask('test_streamlit' , '@port_name')
        def test_streamlit(port_name : str , **kwargs):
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

    @cached_property
    def backend_recorder(self):
        """Get the backend recorder"""
        from src.tasks import BackendTaskRecorder
        backend_recorder = BackendTaskRecorder(**self._recorder_kwargs).resolve_task_id()
        return backend_recorder

    @cached_property
    def script_lock(self):
        """Get the script lock"""
        from src.proj.util.script.script_lock import ScriptLockMultiple
        return ScriptLockMultiple(self.lock_name or self.task_name , self._lock_num , self._lock_timeout)

    @cached_property
    def autorun_task(self):
        """Get the autorun task"""
        from src.proj.util.script.autorun import AutoRunTask
        return AutoRunTask(
            self.task_name , self.task_key , self._forfeit_if_done , self._verbosity ,
            task_id = self.backend_recorder.task_id , markdown_catcher = self._markdown_catcher,
        )

    def __call__(self , func : Callable):
        assert callable(func), 'func must be a callable'

        from src.api.contract import filter_kwargs_explicit_only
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
                from src.api.contract import endpoint_schema
                schema = self.interaction if self.interaction is not None else endpoint_schema(func)
                if schema:
                    archive = schema.get('mail_sync', archive)
                    email = schema.get('email', email)
                email = bool(email)
            elif (path := _resolve_script_header_path()) is not None:
                from src.tasks import ScriptHeader
                header = ScriptHeader.read_from_file(path)
                if header.mail_sync is not None:
                    archive = header.mail_sync
                if email is None:
                    email = header.email
            options['mail_sync'] = archive
            if email is not None:
                options['email'] = email
            self.autorun_task.kwargs = options | kwargs
            from src.automation.scheduling.runner import inherited_lock
            task_func = self.autorun_task(inner)
            if not inherited_lock(self.lock_name or self.task_name):
                task_func = self.script_lock(task_func)
            new_func = self.backend_recorder(task_func)
            return new_func(*args , **kwargs)

        @wraps(func)
        def wrapper(*args, **kwargs):
            from src.proj.util.functional.parallel import is_main_process
            if not is_main_process():
                return inner(*args, **kwargs)
            from src.automation.scheduling.maintenance_gate import script_permit
            from src.automation.scheduling.data_maintenance import priority_scope
            from src.automation.scheduling.runner import inherited_lock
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
    def task_id(self):
        return self.backend_recorder.task_id
