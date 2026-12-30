"""Probe a new CUDA context in a short-lived subprocess, without importing torch here."""
from __future__ import annotations

import subprocess
import sys

__all__ = ['probe']

_PROBE = """
import sys
import torch
if not torch.backends.cuda.is_built():
    sys.exit('PyTorch was built without CUDA')
try:
    torch.cuda.init()
except RuntimeError as exc:
    sys.stderr.write(str(exc))
    sys.exit(42)
"""


def probe() -> tuple[bool | None, str]:
    """Return True for success, False for driver failure, None for an inconclusive probe."""
    try:
        result = subprocess.run([sys.executable, '-c', _PROBE], capture_output=True,
                                text=True, errors='replace', timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc)
    if result.returncode == 0:
        return True, ''
    detail = result.stderr.strip()[-2000:] or f'Probe exited with status {result.returncode}'
    return (False if result.returncode == 42 else None), detail
