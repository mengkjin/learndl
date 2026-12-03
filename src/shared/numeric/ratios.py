"""Polars expressions for ratios whose denominator must be strictly positive."""
from __future__ import annotations

import polars as pl

__all__ = ['positive_ratio']


def positive_ratio(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
    """Exclude undefined observations before downstream aggregation."""
    ratio = numerator / denominator
    return pl.when(denominator.is_finite() & (denominator > 0) & ratio.is_finite()).then(ratio)
