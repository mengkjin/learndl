"""Compatibility exports for src.res.model.runtime.storage."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from src.res.model.storage.deposition import (
        Deposition as Deposition,
    )
    from src.res.model.storage.torch_file import (
        TorchFileStorage as TorchFileStorage,
        StoredTorchFileLoader as StoredTorchFileLoader,
    )
    from src.res.model.storage.checkpoint import (
        Checkpoint as Checkpoint,
        CkptEpochRecord as CkptEpochRecord,
    )
    from src.res.model.storage.container import (
        TypedContainer as TypedContainer,
    )

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    'src.res.model.storage.deposition': ('Deposition',),
    'src.res.model.storage.torch_file': ('TorchFileStorage', 'StoredTorchFileLoader'),
    'src.res.model.storage.checkpoint': ('Checkpoint', 'CkptEpochRecord'),
    'src.res.model.storage.container': ('TypedContainer',),
})
