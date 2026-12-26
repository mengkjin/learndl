"""Validate disclosed Feather statements and provide bounded, gap-only PIT inputs."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from src.proj.db import Load

__all__ = ['RecoveredFilings']

_KEYS = ['secid', 'end_date', 'ann_date']
_META = {*_KEYS, 'ts_code', 'comp_type', 'report_type', 'update_flag', 'end_type', 'f_ann_date'}
_TABLES = ('balance', 'cashflow', 'income')


def _load_table(root: Path, table: str, evidence: pd.DataFrame) -> pd.DataFrame:
    rows = Load.df(root / f'{table}.feather', key_column=None, missing_ok=False)
    if (rows.empty or not _META.issubset(rows) or not rows.report_type.eq('1').all()
            or not rows.update_flag.eq('1').all() or not rows.secid.ge(0).all()):
        raise ValueError(f'Invalid recovered {table} metadata')
    amounts = sorted(set(rows.columns) - _META)
    rows = rows.rename(columns={'ann_date': 'published', 'f_ann_date': 'ann_date'})
    rows = rows.astype(dict.fromkeys([*_KEYS, 'published'], 'int64'))
    if rows.duplicated(_KEYS).any():
        raise ValueError(f'Duplicate recovered {table} filing')
    details = evidence.loc[evidence.table.eq(table)].rename(columns={'available': 'ann_date'})
    boundaries = details[[*_KEYS, 'published', 'stop_exclusive']].drop_duplicates()
    rows = rows.merge(boundaries, on=[*_KEYS, 'published'], how='left', validate='1:1')
    if rows.stop_exclusive.isna().any():
        raise ValueError(f'Missing recovered {table} boundary')
    for row in rows.sort_values(_KEYS).itertuples():
        period, published, start = (date.fromisoformat(str(d)) for d in (row.end_date, row.published, row.ann_date))
        if not period <= published < start or (row.stop_exclusive and date.fromisoformat(str(row.stop_exclusive)) <= start):
            raise ValueError(f'Invalid recovered {table} dates for {row.secid}/{period}')
    ordered = rows.sort_values(_KEYS)
    successor = ordered.groupby(_KEYS[:2]).ann_date.shift(-1)
    if (successor.notna() & (ordered.stop_exclusive.eq(0) | ordered.stop_exclusive.gt(successor))).any():
        raise ValueError(f'Overlapping recovered {table} filings')
    actual = rows.melt(id_vars=_KEYS, value_vars=amounts, var_name='field').dropna(subset=['value'])
    joined = actual.merge(details, on=[*_KEYS, 'field'], how='outer', validate='1:1')
    if (not joined.value_x.eq(joined.value_y).all() or not np.isfinite(joined.value_x).all()
            or set(rows.index) != set(rows.dropna(subset=amounts, how='all').index)):
        raise ValueError(f'Unverified recovered {table} amount')
    return rows.rename(columns={'stop_exclusive': '_until'}).assign(_flag=-2)


class RecoveredFilings:
    """Keep recovered versions out of the vendor cache and raw conflict evidence."""

    def __init__(self, root: Path):
        evidence = Load.df(root / 'evidence.feather', key_column=None, missing_ok=False)
        if (evidence.isna().any().any() or set(evidence.table) != set(_TABLES)
                or not evidence.layer.isin(['original', 'revision']).all()
                or not evidence.sha256.str.fullmatch('[0-9a-f]{64}').all()
                or not evidence.url.str.startswith('https://').all() or not evidence.evidence.str.strip().ne('').all()):
            raise ValueError('Invalid recovered financial evidence')
        self._tables = {table: _load_table(root, table, evidence) for table in _TABLES}
        self.inputs = {
            f'{table}/recovered': sha256(rows.sort_values(_KEYS).to_json(orient='split', index=False,
                                                                        double_precision=15).encode()).hexdigest()
            for table, rows in self._tables.items()
        }

    def filings(self, table: str, quarters: tuple[int, ...]) -> pd.DataFrame:
        rows = self._tables.get(table)
        if rows is None:
            return pd.DataFrame()
        return rows.loc[rows.end_date.isin(quarters)]

    def events(self, table: str, quarters: tuple[int, ...], ids: tuple[int, ...] = ()) -> set[int]:
        rows = self.filings(table, quarters)
        if rows.empty:
            return set()
        if ids:
            rows = rows.loc[rows.secid.isin(ids)]
        return set(rows.ann_date) | (set(rows['_until']) - {0})
