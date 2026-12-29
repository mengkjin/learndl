"""Compatibility alias for src.data.transform.min_chars._catalog, sharing the original module state."""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from src.data.transform.min_chars import _catalog as _implementation

if TYPE_CHECKING:
    from src.data.transform.min_chars._catalog import (
        CSV_FIELDS as CSV_FIELDS,
        CSV_PATH as CSV_PATH,
        catalog_rows as catalog_rows,
        is_selected as is_selected,
        selected_by_db_key as selected_by_db_key,
        write_csv as write_csv,
    )

__all__ = ['CSV_FIELDS', 'CSV_PATH', 'catalog_rows', 'is_selected', 'selected_by_db_key', 'write_csv']

sys.modules[__name__] = _implementation
