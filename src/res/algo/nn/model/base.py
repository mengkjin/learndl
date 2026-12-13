"""Neural models callable from BatchInput or the unpacking NNPredictor."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from torch import Tensor, nn

if TYPE_CHECKING:
    from src.res.model.runtime.core import BatchInput

__all__ = ['BaseNNModel']


class BaseNNModel(nn.Module, ABC):
    """Keep the supervised label outside forward computation."""

    daily_context: tuple[str, ...] = ()

    def forward(
        self, batch: BatchInput | Tensor | list[Tensor] | tuple[Tensor, ...], **kwargs: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        if isinstance(batch, (Tensor, list, tuple)):
            x = batch
        else:
            x = batch.x
            kwargs = batch.kwargs | kwargs
            if self.daily_context and (len(batch) == 0 or not (batch.i[:, 1] == batch.i[0, 1]).all()):
                raise ValueError('Shared market context requires a single-date batch')
        if isinstance(x, Tensor):
            return self.forward_tensor(x, **kwargs)
        if not self.daily_context or len(x) != len(self.daily_context) + 1:
            raise ValueError('Unexpected number of tensor input streams')
        return self.forward_tensor(x[0], **dict(zip(self.daily_context, x[1:], strict=True)), **kwargs)

    @abstractmethod
    def forward_tensor(self, x: Tensor, **kwargs: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Return the score and named representations or auxiliary losses."""
