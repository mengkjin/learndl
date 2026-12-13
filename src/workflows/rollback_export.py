"""Publish factor catalog copies after statistics have been rebuilt."""
from __future__ import annotations

import pandas as pd

from src.res.factor.calculator.hierarchy import StockFactorHierarchy
from src.shared.file_ops import atomic_bytes
from .rollback_transaction import RollbackStage

__all__ = ['factor_export_stage']


def factor_export_stage() -> RollbackStage:
    """Rebuild the factor catalog without using the daily export cache."""
    targets = StockFactorHierarchy.factor_table_paths()

    def content() -> bytes:
        table = StockFactorHierarchy.full_factor_table()
        if table.empty or not table['factor_name'].is_unique:
            raise ValueError('The rebuilt factor catalog is empty or contains duplicate factors')
        return table.to_csv(index=False).encode()

    def write() -> None:
        data = content()
        for path in targets:
            atomic_bytes(path, data)

    def verify() -> None:
        data = content()
        for path in targets:
            if path.read_bytes() != data:
                raise ValueError(f'Factor catalog does not match rebuilt factors: {path}')
            if pd.read_csv(path).empty:
                raise ValueError(f'Empty factor catalog: {path}')

    return RollbackStage('factor-table', targets, write, verify)
