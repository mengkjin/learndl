"""Read reviewed financial filing rows shipped with the project."""
from __future__ import annotations

from datetime import date
import math
import csv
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

    def __init__(self, root: Path, announcement_fields: dict[str, str], *, issuers: Path | None = None):
        self._aliases: list[tuple[int, int, int]] = []
        self._fields: dict[tuple[str, str], pd.DataFrame] = {}
        if issuers is not None:
            with issuers.open(encoding='utf-8') as file:
                for record in csv.DictReader(file):
                    listed = int(record['list_date'])
                    if not _valid_date(listed) or not record['source']:
                        raise ValueError('Invalid issuer history')
                    self._aliases.append((int(record['old_code']), int(record['new_code']), listed))
            if len({code for pair in self._aliases for code in pair[:2]}) != 2 * len(self._aliases):
                raise ValueError('Ambiguous issuer history')
        fields = root / 'fields.csv'
        if fields.is_file():
            groups: dict[tuple[str, str], list[dict[str, int | float]]] = {}
            with fields.open(encoding='utf-8') as file:
                for record in csv.DictReader(file):
                    table, field = record['table'], record['field']
                    period, secid, day = (int(record[key]) for key in ('end_date', 'secid', 'ann_date'))
                    if (table not in announcement_fields or not record['source'] or int(record['update_flag']) != _UPDATE_FLAG
                            or secid < 0 or not _valid_date(period) or not _valid_date(day) or day < period
                            or not field.isidentifier() or field in _SCOPE_FIELDS | {'_flag', 'update_flag'}):
                        raise ValueError(f'Invalid field supplement {record}')
                    raw = record['value']
                    value = float('nan') if raw in ('withdrawn', 'unresolved') else float(raw)
                    if not math.isfinite(value) and raw not in ('withdrawn', 'unresolved'):
                        raise ValueError(f'Invalid value {record}')
                    groups.setdefault((table, field), []).append(
                        {'secid': secid, 'end_date': period, 'ann_date': day, '_flag': _UPDATE_FLAG, field: value})
            for key, records in groups.items():
                frame = pd.DataFrame(records)
                if frame.duplicated(['secid', 'end_date', 'ann_date']).any():
                    raise ValueError('Duplicate field supplement')
                self._fields[key] = frame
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

    def field_rows(self, table: str, field: str, quarters: tuple[int, ...]) -> pd.DataFrame:
        """Only include overrides for the queried field in the PIT selection."""
        rows = self._fields.get((table, field))
        if rows is None:
            return pd.DataFrame()
        return rows.loc[rows.end_date.isin(quarters)]

    def alias(self, rows: pd.DataFrame, asof: int) -> pd.DataFrame:
        """Resolve an issuer only within a financial observation, never in the trading universe."""
        if not self._aliases or rows.empty:
            return rows
        replacements = {old: new for old, new, listed in self._aliases if asof >= listed}
        replacements.update({new: old for old, new, listed in self._aliases if asof < listed})
        mask = rows.secid.isin(replacements)
        if not mask.any():
            return rows
        # Some suppliers keep publishing under a retired ticker after a transfer.
        # Only bridge reports for periods that predate the new listing.
        if 'end_date' in rows:
            bounds = {code: day for old, new, day in self._aliases for code in (old, new)}
            mask &= pd.to_numeric(rows.end_date).lt(rows.secid.map(bounds))
        result = rows.copy()
        result.loc[mask, 'secid'] = rows.loc[mask, 'secid'].map(replacements)
        return result

    def events(self, table: str, quarters: tuple[int, ...]) -> list[int]:
        dates = [listed for _, _, listed in self._aliases]
        for (source, _), frame in self._fields.items():
            if source == table:
                dates.extend(frame.loc[frame.end_date.isin(quarters), 'ann_date'].tolist())
        return dates
