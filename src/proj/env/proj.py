"""Non-instantiable project facade: config namespaces, verbosity, logging, and shared instances."""
from __future__ import annotations
from typing import Any , Literal , TypeAlias

from src.__version__ import __version__
from src.proj.core import Silence , NoInstanceMeta
from .machine import MACHINE
from .debug_mode import DebugMode
from .verbosity import Verbosity , VerbosityLevel
from .variable import LogWriterFile , UniqueFileList , InstanceCollection

__all__ = ['Proj']

StartupCheckScope : TypeAlias = Literal['os', 'script'] | None

class ProjMeta(NoInstanceMeta):
    """Metaclass for ``Proj``: blocks direct instantiation and exposes module-level descriptors."""
    log_writer = LogWriterFile()
    
class Proj(metaclass=ProjMeta):
    """Static entry point: ``Conf``, ``vb``, ``instances``, paths to log writer and file lists."""
    vb = Verbosity()
    silence = Silence()
    debug = DebugMode()

    instances = InstanceCollection()
    email_attachments = UniqueFileList('email_attachments')
    exit_files = UniqueFileList('exit_files')
    version = __version__

    @classmethod
    def verbose(cls , vb_level : VerbosityLevel | None = 1):
        return cls.debug['complete_verbosity'] or not cls.vb.ignore(vb_level)

    @classmethod
    def info(cls, *, include_device: bool = True) -> dict[str, Any]:
        """Merge ``MACHINE.info()`` with verbosity and log-writer summary."""
        return {**MACHINE.info(include_device=include_device), 'Proj Verbosity' : cls.vb, 'Proj Log File' : cls.log_writer}

    @classmethod
    def check_server_cuda(cls, once_type: StartupCheckScope = None) -> None:
        """Log an error once when a configured CUDA server cannot use CUDA."""
        if not MACHINE.cuda_server:
            return

        from src.proj.log import Logger
        try:
            import torch
            available = torch.cuda.is_available()
        except (ImportError, OSError, RuntimeError) as exc:
            message = f'[{MACHINE.name}] CUDA probe unavailable: {exc}'
        else:
            if available:
                return
            message = f'[{MACHINE.name}] server should have cuda but not available, please check the cuda status'
        Logger.only_once(message, printer='error', object='logger' if once_type == 'script' else 'os',
                         mark='server_cuda_unavailable')

    @classmethod
    def print_disk_info(cls):
        """Show disk space info in the best way."""
        from src.proj.util.functional.disk import print_disk_space

        print_disk_space()
