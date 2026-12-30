"""
Discover pipeline scripts and expose their execution and parameter metadata.

Classes
-------
PathItem
    Represents a single file or folder under the scripts root, with helpers for
    recursive discovery and filtering of valid pipeline scripts.
ScriptRunner
    High-level facade over a :class:`PathItem` that combines header metadata with
    task-building capabilities.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import ClassVar, Sequence, TYPE_CHECKING
from dataclasses import dataclass

from src.proj import PATH , MACHINE , Base
from .script_header import ReadyStatus, ScriptHeader
from .identity import runs_page_url

if TYPE_CHECKING:
    from .item import TaskItem
    from .queue import TaskQueue

__all__ = ['PathItem' , 'ScriptRunner' , 'iter_runnable_scripts']


def _format_path(script_key : str) -> str:
    """get human-readable breadcrumb path, e.g. ``'Data > Train Data'`` from script_key"""
    return ' > '.join(re.sub(r'^\d+ ', '', p).title()
                      for p in Path(script_key.replace('_', ' ')).with_suffix('').parts)
@dataclass
class PathItem:
    """A single file or directory entry rooted under the scripts folder.

    Attributes
    ----------
    path:
        Absolute :class:`~pathlib.Path` of the item.
    level:
        Nesting depth relative to the scripts root (0 = top-level).
    ignore_patterns:
        Regex patterns that cause an item to be skipped during discovery.
    """
    path: Path
    level: int

    ignore_patterns : ClassVar[tuple[str, ...]] = (r'^db.py$' , r'^util$' , r'^\.(.*)$' , r'^_(.*)$')

    @property
    def name(self) -> str:
        """Basename of the path."""
        return self.path.name

    @property
    def is_dir(self) -> bool:
        """True if this item is a directory."""
        return self.path.is_dir()

    @property
    def is_file(self) -> bool:
        """True if this item is a regular file (not a directory)."""
        return not self.path.is_dir()

    @property
    def relative(self) -> Path:
        """Path relative to the project scripts root (``PATH.scpt``)."""
        return self.path.relative_to(PATH.scpt)

    @property
    def absolute(self) -> Path:
        """Absolute resolved path."""
        return self.path.absolute()

    @classmethod
    def iter_folder(cls, folder_path: Base.strPath = PATH.scpt, level: int = 0 ,
                    min_level: int = 0 , max_level: int = 2) -> list[PathItem]:
        """get all valid items from folder recursively"""
        items : list[PathItem] = []
        if level < min_level or level > max_level:
            return items
        folder_path = Path(folder_path)
        assert folder_path.is_dir() , f'{folder_path} is not a folder'

        for item in folder_path.iterdir():
            if item.is_file() and item.suffix != '.py':
                continue
            if any(re.match(pattern, item.name) for pattern in cls.ignore_patterns):
                 continue
            if item.is_dir() and not list(item.iterdir()):
                continue
            items.append(cls(item , level))
            if item.is_dir():
                items.extend(cls.iter_folder(item , level + 1 , min_level , max_level))

        items.sort(key=lambda x: (x.path))
        return items

    def script_runner(self) -> ScriptRunner:
        """Construct a :class:`ScriptRunner` wrapping this item."""
        return ScriptRunner(self)

    @property
    def script_key(self) -> str:
        """Unique string key: posix path relative to the scripts root (stable on Windows)."""
        return self.relative.as_posix()

    @property
    def format_path(self) -> str:
        """Human-readable breadcrumb path, e.g. ``'Data > Train Data'``."""
        return _format_path(self.script_key)

    @classmethod
    def from_key(cls , script_key : str , base_dir : Path = PATH.scpt) -> PathItem:
        """Construct a :class:`PathItem` from a *script_key* string and optional base directory."""
        parts = Path(script_key).parts
        return PathItem(base_dir.joinpath(*parts) , len(parts) - 1)

    @classmethod
    def from_path(cls , path : Path) -> PathItem:
        """Construct a :class:`PathItem` from an absolute path that must be under ``PATH.scpt``."""
        if not path.is_relative_to(PATH.scpt):
            raise ValueError(f'{path} is not a relative path to {PATH.scpt} , connot convert to PathItem')
        return cls.from_key(str(path.relative_to(PATH.scpt)))


class ScriptRunner:
    """High-level facade over a :class:`PathItem` that couples header metadata with task building.

    Caches the parsed :class:`ScriptHeader` on construction so subsequent property
    accesses are cheap.

    Parameters
    ----------
    path_item:
        A file-level :class:`PathItem` pointing to a ``.py`` script.
    """
    def __init__(self, path_item: PathItem) -> None:
        """Initialise runner from *path_item*, asserting it is a Python file."""
        self.path = path_item
        assert self.script.is_file() and self.script.suffix == '.py', f'{self.script} is not a python script'
        self.header = ScriptHeader.read_from_file(self.script)

    def __repr__(self) -> str:
        """Return a debug representation showing the script path."""
        return f"ScriptRunner(script={self.script})"

    @classmethod
    def from_key(cls , script_key : str) -> ScriptRunner:
        """Construct a :class:`ScriptRunner` from a *script_key* string."""
        return PathItem.from_key(script_key).script_runner()

    @property
    def id(self) -> str:
        """Unique identifier: the absolute path as a string."""
        return str(self.script)

    def __eq__(self, other : object) -> bool:
        """Compare runners by their ``id``; also accepts a plain string."""
        if isinstance(other, ScriptRunner):
            return self.id == other.id
        elif isinstance(other, str):
            return self.id == other
        return False

    @property
    def script(self) -> Path:
        """Absolute path to the script file."""
        return self.path.absolute

    @property
    def level(self) -> int:
        """Nesting depth of the script relative to the scripts root."""
        return self.path.level

    @property
    def script_name(self) -> str:
        """Display name of the script: numeric prefix stripped, underscores → spaces, Title Case."""
        return re.sub(r'^\d+_', '', self.script.stem).replace('_', ' ').title()

    @property
    def script_key(self) -> str:
        """Unique string key: posix path relative to the scripts root (stable on Windows)."""
        return self.path.relative.as_posix()

    @property
    def page_url(self) -> str:
        """get runs page url"""
        return runs_page_url(self.script_key)

    @property
    def script_group(self) -> str:
        """Top-level group name (e.g. ``'data'``, ``'train'``) with numeric prefix stripped."""
        return re.sub(r'^\d+_', '', Path(self.script_key).parts[0]).lower()

    @property
    def format_path(self) -> str:
        """Human-readable breadcrumb path, e.g. ``'Data > Train Data'``."""
        return _format_path(self.script_key)

    @property
    def path_parts(self) -> list[str]:
        """List of breadcrumb path components with numeric prefixes stripped."""
        return [re.sub(r'^\d+_', '', part).replace('_', ' ').title() for part in self.path.relative.parts]

    @property
    def desc(self) -> str:
        """Short description from the script header (Title Case)."""
        return self.header.description.title()

    @property
    def disabled(self) -> bool:
        """True if the script header marks this script as disabled or blacklisted."""
        return self.header.disabled

    @property
    def content(self) -> str:
        """Long-form content text from the script header."""
        return self.header.content

    @property
    def todo(self) -> str:
        """Pending work notes from the script header."""
        return self.header.todo

    @property
    def blacklisted(self) -> bool:
        """Blacklisted flag from the script header."""
        return MACHINE.name in self.header.blacklist.get('machine', [])

    @property
    def ready(self) -> ReadyStatus:
        """Readiness status delegated to :attr:`ScriptHeader.ready`."""
        return self.header.ready

    @property
    def pipeline_runnable(self) -> bool:
        """Whether this script belongs in the current host's run menu."""
        group = self.path.relative.parts[0]
        return bool(self.ready and self.header.entrypoint == 'pipeline' and re.match(r'^\d+_', group))

    @property
    def information(self) -> str:
        """Combined content and todo text for display."""
        infos = f"""
{self.content} /
{self.todo}
"""
        return infos

    def build_task(self , queue : TaskQueue | None = None , mode: Base.lit.RunScriptMode = 'shell' , **kwargs) -> TaskItem:
        """Create and configure a :class:`TaskItem` ready to execute this script.

        Parameters
        ----------
        queue:
            Optional :class:`TaskQueue` to register the new task with.
        mode:
            Execution mode forwarded to :meth:`TaskItem.set_script_cmd`.
        **kwargs:
            Extra parameters passed to the script command.

        Returns
        -------
        TaskItem
            The newly created (not yet started) task item.
        """
        from .command import ScriptCmd
        from .identity import submission_fingerprint
        from .item import TaskItem
        from .param_schema import ScriptParamSchema
        from .recorder import BackendTaskRecorder

        item = TaskItem(str(self.script), source='app')
        params = {key: value for key, value in kwargs.items() if key != 'task_id'}
        item.script_cmd = ScriptCmd(self.script, params | {'source': item.source}, mode)
        schema = ScriptParamSchema.from_source(self.script)
        fingerprint = None
        if schema is not None:
            effective = schema.signature_defaults | {
                key: BackendTaskRecorder.coerce_argument(str(value))
                for key, value in params.items() if key in schema.signature_names and str(value).strip()
            }
            fingerprint = submission_fingerprint(effective)
        return item.register(queue, fingerprint=fingerprint)

    def preview_cmd(self , mode: Base.lit.RunScriptMode = 'shell' , **kwargs) -> str:
        """Return the command string that *would* be used to run the script, without executing it.

        Parameters
        ----------
        mode:
            Execution mode forwarded to :meth:`TaskItem.preview_cmd`.
        **kwargs:
            Extra parameters included in the preview command.

        Returns
        -------
        str
            The formatted command string.
        """
        from .item import TaskItem

        return TaskItem.preview_cmd(self.script , 'app' , mode , **kwargs)


def iter_runnable_scripts(items: Sequence[PathItem] | None = None) -> list[ScriptRunner]:
    """Return pipeline scripts runnable on this machine."""
    runners: list[ScriptRunner] = []
    if items is None:
        items = PathItem.iter_folder(PATH.scpt, min_level=0, max_level=2)
    for item in items:
        if not item.is_file or item.level == 0 or item.path.suffix != '.py':
            continue
        runner = item.script_runner()
        if runner.pipeline_runnable:
            runners.append(runner)
    runners.sort(key=lambda runner: runner.script_key)
    return runners
