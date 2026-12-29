"""Compatibility alias for src.data.transform.listing_price, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.data.transform import listing_price as _implementation

if TYPE_CHECKING:
    from src.data.transform.listing_price import (
        ListingPriceUpdater as ListingPriceUpdater,
    )

__all__ = ['ListingPriceUpdater']

sys.modules[__name__] = _implementation
