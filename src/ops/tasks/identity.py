"""Task identity and timestamp helpers."""
from __future__ import annotations

from datetime import datetime
from collections.abc import Mapping
from hashlib import sha256
import json
import re
from typing import Literal, TypeAlias

__all__ = ['RunSource', 'TimeType', 'InfoType', 'timestamp', 'runs_page_url', 'submission_fingerprint']

RunSource : TypeAlias = Literal['script' , 'shell' , 'os'] | str
TimeType : TypeAlias = Literal['create', 'start', 'end']
InfoType : TypeAlias = Literal['all' , 'enter' , 'exit']

def submission_fingerprint(parameters: Mapping[str, object]) -> str | None:
    """Identify effective business arguments without storing their values."""
    runtime = {'task_id', 'source', 'email', 'mail_sync', 'running_status'}
    def encode(value: object) -> object:
        if value is None or type(value) in (bool, int, float, str):
            return value
        if isinstance(value, (list, tuple)):
            return [type(value).__name__, [encode(item) for item in value]]
        if isinstance(value, dict) and all(isinstance(key, str) for key in value):
            return ['dict', {key: encode(item) for key, item in value.items()}]
        raise TypeError('Unsupported task parameter')

    business = {key: value for key, value in parameters.items() if key not in runtime}
    try:
        encoded = json.dumps(
            encode(business), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'),
        ).encode()
    except (TypeError, ValueError, OverflowError):
        return None
    return sha256(encoded).hexdigest()


def timestamp() -> float:
    """Return the current UTC time as a POSIX timestamp (seconds since epoch)."""
    return datetime.now().timestamp()

def runs_page_url(script_key : str):
    """get runs page url"""
    return "pages/_" + re.sub(r'[/\\]', '_', script_key)
