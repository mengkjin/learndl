"""Compatibility alias for src.res.model.storage.torch_file."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.storage.torch_file import (
        TorchFileStorage as TorchFileStorage,
        StoredTorchFileLoader as StoredTorchFileLoader,
        T as T,
        ShuffleTime as ShuffleTime,
        ShuffleOption as ShuffleOption,
    )

from src.res.model.storage import torch_file as _implementation

__all__ = ['TorchFileStorage', 'StoredTorchFileLoader', 'T', 'ShuffleTime', 'ShuffleOption']

sys.modules[__name__] = _implementation
