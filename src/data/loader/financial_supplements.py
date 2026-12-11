"""Read reviewed financial filing rows shipped with the project."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
from pandas.api.types import infer_dtype

from src.proj import PATH

__all__ = ['FinancialSupplements']

_UPDATE_FLAG = 99
_SCOPE_FIELDS = {'end_date', 'secid', 'ann_date'}


def _valid_date(value: int) -> bool:
    try:
        date(value // 10000, value // 100 % 100, value % 100)
    except (OverflowError, ValueError):
        return False
    return True


class FinancialSupplements:
    """Index complete filing rows by table and reporting period at startup."""

    def __init__(self, root: Path, announcement_fields: dict[str, str]):
        self._rows: dict[tuple[str, int], list[dict[str, str | int | float | bool | None]]] = {}
        seen: set[tuple[str, int, int, int]] = set()
        for path in sorted(root.glob('*/*.json')):
            table = path.parent.name
            announcement_field = announcement_fields.get(table)
            if announcement_field is None:
                raise ValueError(f'{path}: unsupported financial supplement table {table}')
            try:
                record = PATH.read_json(path)
                scope, row = record['scope'], record['row']
                if not isinstance(scope, dict) or scope.keys() != _SCOPE_FIELDS or not isinstance(row, dict):
                    raise ValueError('expected scope with end_date, secid and ann_date, plus a filing row')
                period, secid, announced = (scope[field] for field in ('end_date', 'secid', 'ann_date'))
                if (any(type(value) is not int for value in (period, secid, announced))
                        or secid < 0 or not _valid_date(period) or not _valid_date(announced) or announced < period):
                    raise ValueError('invalid filing scope')
                if type(row.get('secid')) is not int or row['secid'] != secid:
                    raise ValueError('secid does not match the filing scope as an integer')
                for field, expected in (('end_date', period), (announcement_field, announced)):
                    if str(row[field]) != str(expected):
                        raise ValueError(f'{field} does not match the filing scope')
                if type(row.get('update_flag')) is not int or row['update_flag'] != _UPDATE_FLAG:
                    raise ValueError(f'expected update_flag {_UPDATE_FLAG}')
                if any(not isinstance(value, (str, int, float, bool, type(None))) for value in row.values()):
                    raise ValueError('filing values must be scalars or null')
                identity = table, period, secid, announced
                if identity in seen:
                    raise ValueError(f'duplicate filing scope {identity}')
                seen.add(identity)
                self._rows.setdefault((table, period), []).append(row)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f'{path}: {error}') from error

    def append(self, table: str, period: int, frame: pd.DataFrame) -> pd.DataFrame:
        """Append reviewed rows to a read result, preserving the original filings."""
        rows = self._rows.get((table, period))
        if rows is None:
            return frame
        supplemental = pd.DataFrame(rows)
        if frame.empty and not len(frame.columns):
            return supplemental
        if 'update_flag' in frame and infer_dtype(frame['update_flag'], skipna=True) == 'string':
            supplemental['update_flag'] = supplemental['update_flag'].astype(str)
        for column in frame.columns.intersection(supplemental.columns):
            if frame[column].dtype.kind == 'f':
                supplemental[column] = supplemental[column].astype(frame[column].dtype)
        return pd.concat([frame, supplemental], ignore_index=True)
