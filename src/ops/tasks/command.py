"""Build cross-platform commands to run Python scripts in a new terminal or subprocess."""
from __future__ import annotations
from pathlib import Path

from src.proj.core import strPath
from src.proj.core.literals import RunScriptMode
from src.proj.env.path import PATH
from src.shared.project_root import checkout_python

__all__ = ['ScriptCmd']

class ScriptCmd:
    """Compose shell / OS-level invocations (macOS AppleScript, Windows/Linux shell) for a script path."""

    macos_terminal_profile_name = 'Basic'
    macos_tempfile_method = False
    def __init__(
        self , script : strPath , params : dict | None = None , 
        mode: RunScriptMode = 'shell' , **kwargs
    ):
        self.script = (str(script.absolute()) if isinstance(script , Path) else script)
        self.py_path = checkout_python(PATH.main)
        self.params = params or {}
        assert mode in ['shell', 'os'] , f'Invalid mode: {mode}'
        self.mode = mode
        self.kwargs = kwargs

    def __repr__(self):
        return f'TerminalCmd(script={self.script}, params={self.params}, mode={self.mode})'

    def __str__(self):
        return self.format_command()

    def format_command(self, *, task_id: str | None = None) -> str:
        """Render either the command preview or the command for a reserved task ID."""
        from src.shared.commands import format_python_command

        params = self.params if task_id is None else self.params | {'task_id': task_id}
        return format_python_command(self.script, py_path=self.py_path, kwargs=params,
                                     module="src.shared.python_script")
    
    def get_real_pid(self):
        from src.ops.tasks.discovery import ProcessDiscovery
        pids = ProcessDiscovery.wait_for_running_instances(script=self.script, task_id=self.params.get('task_id',None))
        return pids[-1] if pids else None

    def run(self , as_workspace: str | None = None , from_workspace: str | None = None):
        from src.ops.terminal import Shell
        if self.mode == 'shell':
            Shell.open(str(self), cwd=PATH.main, title=Path(self.script).name,
                       as_workspace=as_workspace, from_workspace=from_workspace)
        else:
            from src.shared.commands import format_python_argv

            argv = format_python_argv(self.script, kwargs=self.params, py_path=self.py_path,
                                      module="src.shared.python_script")
            Shell.run(argv, cwd=PATH.main)
        return self
