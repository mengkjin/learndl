"""Check CUDA availability before training without starting Watchdog machinery."""
from __future__ import annotations

from src.proj import MACHINE

from . import cuda_probe

__all__ = ['require_training_cuda']


def require_training_cuda() -> None:
    """Check a fresh CUDA context before starting training on a CUDA server."""
    if MACHINE.cuda_server:
        from src.proj.util.script.result import TrainingCudaUnavailable
        available, detail = cuda_probe.probe()
        if available is not True:
            reason = 'CUDA unavailable' if available is False else 'CUDA probe unavailable'
            raise TrainingCudaUnavailable(f'{reason} on {MACHINE.name}: {detail}')
