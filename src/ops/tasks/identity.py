"""Task identity and timestamp helpers."""
from __future__ import annotations

from datetime import datetime
import re
from typing import Literal, TypeAlias

__all__ = ['RunSource', 'TimeType', 'InfoType', 'timestamp', 'runs_page_url']

RunSource : TypeAlias = Literal['script' , 'shell' , 'os'] | str
TimeType : TypeAlias = Literal['create', 'start', 'end']
InfoType : TypeAlias = Literal['all' , 'enter' , 'exit']

def timestamp() -> float:
    """Return the current UTC time as a POSIX timestamp (seconds since epoch)."""
    return datetime.now().timestamp()

def runs_page_url(script_key : str):
    """get runs page url"""
    return "pages/_" + re.sub(r'[/\\]', '_', script_key)
