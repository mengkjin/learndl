"""Resolve artifact exchange settings for local producers and delivery workers without loading either."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import re
import socket
from typing import Final

from .file_ops import real_tree
from .project_root import find_project_root

__all__ = ['Config', 'sandboxed', 'ROOT', 'DEFAULT_CONFIG', 'MAX_BYTES', 'MAX_FILES', 'PACKAGE_DIRECTORY', 'TASK_LOG_CLEANUP']

ROOT = find_project_root(__file__)
DEFAULT_CONFIG = ROOT / '.local_resources/artifact_exchange/config.json'
MAX_BYTES = 4 * 1024**3
MAX_FILES = 50000
PACKAGE_DIRECTORY = 'artifact_exchange'
TASK_LOG_CLEANUP: Final = 'receiver_archive'


def sandboxed():
    return bool(os.environ.get('LEARNDL_AUTOFIX_ID')) or Path('/run/learndl-autofix.json').exists()


@dataclass
class Config:
    enabled: bool = False
    role: str = 'receiver'
    shared_root: Path = Path.home() / 'workspace/Syncthing'
    state: Path = ROOT / '.local_resources/artifact_exchange'
    results: Path = ROOT / 'results'
    max_bytes: int = MAX_BYTES
    max_files: int = MAX_FILES
    source_host: str = field(default_factory=socket.gethostname)
    production_root: Path | None = None
    task_log_cleanup: str = TASK_LOG_CLEANUP
    trading_ports_mail_dir: Path | None = None
    trading_ports_mail_host: str = ''
    trading_ports_mail_since: str = ''

    def __post_init__(self):
        paths = ('shared_root', 'state', 'results')
        if self.production_root is not None:
            paths += ('production_root',)
        if self.trading_ports_mail_dir is not None:
            paths += ('trading_ports_mail_dir',)
        for name in paths:
            p = Path(os.path.expandvars(os.path.expanduser(str(getattr(self, name)))))
            if not p.is_absolute():
                raise ValueError(f'{name} must be absolute')
            setattr(self, name, real_tree(p))
        if self.role not in ('publisher', 'receiver') or self.max_bytes <= 0 or self.max_files <= 0:
            raise ValueError('Invalid role or limits')
        if self.task_log_cleanup not in ('receiver_archive', 'publisher_expiry'):
            raise ValueError('Invalid task log cleanup policy')
        for p in (self.state, self.results, self.production_root):
            if p is None:
                continue
            if p.is_relative_to(self.shared_root) or self.shared_root.is_relative_to(p):
                raise ValueError('Shared and private paths must not overlap')
        target = self.trading_ports_mail_dir
        if target is not None:
            if self.role != 'receiver' or not self.trading_ports_mail_host:
                raise ValueError('Trading ports mail delivery requires a receiver and a source host')
            if self.trading_ports_mail_since:
                if not re.fullmatch(r'[0-9]{8}', self.trading_ports_mail_since):
                    raise ValueError('trading_ports_mail_since must be YYYYMMDD')
                datetime.strptime(self.trading_ports_mail_since, '%Y%m%d')
            for private in (self.shared_root, self.state, self.results):
                if target.is_relative_to(private) or private.is_relative_to(target):
                    raise ValueError('Trading ports mail destination must be separate from the archive and share')

    @classmethod
    def load(cls, path=None):
        p = Path(path or os.environ.get('LEARNDL_ARTIFACT_CONFIG', DEFAULT_CONFIG))
        values = json.loads(p.read_text()) if p.exists() else {}
        config = cls(**values)
        identity = config.state / 'source_host.json'
        if 'source_host' not in values and identity.exists():
            config.source_host = json.loads(identity.read_text())['source_host']
        return config

    @property
    def inbox(self):
        return Path(self.shared_root) / PACKAGE_DIRECTORY

    @property
    def production(self):
        return self.production_root or self.results.parent
