"""Close-to-close Top 50 replay with next-session execution and cash constraints."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.util.prices.factors import effective_factors

__all__ = ['Book', 'execution']


def execution(day: pd.DataFrame, date: int | None = None) -> pd.DataFrame:
    tradable = day.close.gt(0) & np.isfinite(day.close) & day.volume.gt(0) & day.status.eq(1)
    factor = day.adjfactor.astype(float)
    missing = tradable & factor.isna()
    if missing.any():
        rows = day.loc[missing].rename_axis('secid').reset_index()
        factor.loc[missing] = effective_factors(rows, date).to_numpy()
    price = day.close * factor
    valid = tradable & price.gt(0) & np.isfinite(price)
    return pd.DataFrame({'price': price.where(valid), 'buy': valid & day.limit.le(0),
                         'sell': valid & day.limit.ge(0)})


@dataclass
class Book:
    """Maintain adjusted shares. A missing quote freezes the mark and blocks both sides."""

    commission: float = .0003
    slippage: float = .001
    cash: float = 1.
    shares: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    mark: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    nav: float = 1.
    started: bool = False

    def step(self, date: int, quotes: pd.DataFrame, target: pd.Index | None) -> dict[str, float]:
        """None means no new signal, never a liquidation or reuse of a stale score."""
        if target is None and not self.started:
            return {}
        self.started = True
        index = self.shares.index if target is None else self.shares.index.union(target)
        snapshot = quotes.reindex(index)
        price = snapshot.price.fillna(self.mark)
        held = self.shares.reindex(index, fill_value=0.) * price.fillna(0.)
        gross = self.cash + held.sum()
        desired = held.copy() if target is None else pd.Series(0., index=index)
        if target is not None and len(target):
            desired.loc[target] = gross / len(target)
        sell = (held - desired).clip(lower=0).where(snapshot.sell.eq(True), 0.)
        buy = (desired - held).clip(lower=0).where(snapshot.buy.eq(True), 0.)
        fee = self.commission + self.slippage
        tax = .0005 if date >= 20230828 else .001
        sold = sell.sum()
        available = self.cash + sold * (1 - fee - tax)
        if buy.sum() > 0:
            buy *= min(1., max(0., available) / (buy.sum() * (1 + fee)))
        bought = buy.sum()
        self.cash = available - bought * (1 + fee)
        amounts = held - sell + buy
        amounts = amounts[amounts > 0]
        self.mark = price.loc[amounts.index]
        self.shares = amounts / self.mark
        previous, self.nav = self.nav, self.cash + amounts.sum()
        return {'net': self.nav / previous - 1, 'gross': gross / previous - 1,
                'turnover': (sold + bought) / (2 * gross), 'holdings': len(amounts),
                'cost': ((sold + bought) * fee + sold * tax) / previous,
                'frozen': int(snapshot.price.reindex(amounts.index).isna().sum())}
