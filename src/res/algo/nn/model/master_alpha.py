"""Scale Qlib panels over the current MASTER cross section and expose both raw kernels."""
from __future__ import annotations

import torch
from torch import Tensor

from src.shared.numeric.qlib import ALPHA158, ALPHA360, alpha158, alpha360

__all__ = ['ALPHA158', 'ALPHA360', 'alpha158', 'alpha360', 'scale_alpha']


def scale_alpha(raw: Tensor) -> Tensor:
    """Robust scaling across the signal-date peers, separately by token and feature."""
    values = raw.movedim(0, -1).contiguous()
    values = values.masked_fill(~torch.isfinite(values), torch.nan)
    centered = values - values.nanmedian(-1, keepdim=True).values
    scale = 1.4826 * centered.abs().nanmedian(-1, keepdim=True).values
    # Discrete columns can have zero MAD even when some stocks differ.
    rms = centered.square().nanmean(-1, keepdim=True).sqrt()
    scale = torch.where(scale > 1e-6, scale, rms.clamp_min(1e-6))
    return (centered / scale).nan_to_num_().clamp_(-3, 3).movedim(-1, 0)
