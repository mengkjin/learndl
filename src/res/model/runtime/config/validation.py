"""Compatibility alias for src.res.model.config.validation."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.res.model.config.validation import (
        check_astgnn_config as check_astgnn_config,
        check_astgnn_base_config as check_astgnn_base_config,
        check_master_config as check_master_config,
        check_ht_master_config as check_ht_master_config,
        check_phase_config as check_phase_config,
        check_stock_jepa_config as check_stock_jepa_config,
    )

from src.res.model.config import validation as _implementation

__all__ = ['check_astgnn_config', 'check_astgnn_base_config', 'check_master_config', 'check_ht_master_config', 'check_phase_config', 'check_stock_jepa_config']

sys.modules[__name__] = _implementation
