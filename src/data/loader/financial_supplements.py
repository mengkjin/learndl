"""Read reviewed financial filing rows shipped with the project."""
from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path
from typing import TypedDict
from zoneinfo import ZoneInfo

import pandas as pd
from pandas.api.types import infer_dtype

from src.proj import PATH
from .financial_recovery import RecoveredFilings

__all__ = ['FinancialSupplements']

_UPDATE_FLAG = 99
_SCOPE_FIELDS = {'end_date', 'secid', 'ann_date'}


class _FilingScope(TypedDict):
    secid: int
    end_date: int
    ann_date: int


def _valid_date(value: int) -> bool:
    try:
        date(value // 10000, value // 100 % 100, value % 100)
    except (OverflowError, ValueError):
        return False
    return True


def _filing_scope(raw: object) -> _FilingScope:
    if not isinstance(raw, dict) or raw.keys() != _SCOPE_FIELDS:
        raise ValueError('expected scope with end_date, secid and ann_date')
    period, secid, announced = raw['end_date'], raw['secid'], raw['ann_date']
    if (type(period) is not int or type(secid) is not int or type(announced) is not int
            or secid < 0 or not _valid_date(period) or not _valid_date(announced) or announced < period):
        raise ValueError('invalid filing scope')
    return {'secid': secid, 'end_date': period, 'ann_date': announced}


def _validate_publication(published_at: object, day: int) -> int | None:
    if published_at is None:
        return
    if not isinstance(published_at, str):
        raise ValueError('published_at must be an ISO date or timestamp')
    publication = datetime.fromisoformat(published_at)
    if published_at != publication.date().isoformat():
        if publication.utcoffset() is None:
            raise ValueError('Publication timestamps require a UTC offset')
        publication = publication.astimezone(ZoneInfo('Asia/Shanghai'))
    if date.fromisoformat(str(day)) < publication.date():
        raise ValueError('PIT date precedes publication')
    return int(publication.strftime('%Y%m%d'))


def _read_filings(path: Path) -> Iterator[tuple[_FilingScope, dict[str, object]]]:
    document = PATH.read_json(path)
    if not isinstance(document, dict):
        raise ValueError('expected a financial supplement object')
    bundled = 'filings' in document
    filings = document['filings'] if bundled else [document]
    if bundled and (document.keys() != {'filings'} or not isinstance(filings, list) or not filings):
        raise ValueError('expected only a nonempty filings array')
    for record in filings:
        if not isinstance(record, dict):
            raise ValueError('expected a filing object')
        scope = _filing_scope(record['scope'])
        if bundled and path.stem != str(scope['secid']):
            raise ValueError(f'filing secid {scope["secid"]} does not match its filename')
        yield scope, record


class FinancialSupplements:
    """Index reviewed filings and field corrections."""

    def __init__(self, root: Path, announcement_fields: dict[str, str], *, issuers: Path | None = None,
                 recovered: bool = False, include_revisions: bool = True):
        self.recovered = RecoveredFilings(root / 'recovered') if recovered else None
        self._aliases: list[tuple[int, int, int]] = []
        self._fields: dict[tuple[str, str], pd.DataFrame] = {}
        self._vendor_exclusions: dict[tuple[str, str], set[tuple[int, int, int]]] = {}
        if issuers is not None:
            with issuers.open(encoding='utf-8') as file:
                for record in csv.DictReader(file):
                    listed = int(record['list_date'])
                    if not _valid_date(listed) or not record['source']:
                        raise ValueError('Invalid issuer history')
                    self._aliases.append((int(record['old_code']), int(record['new_code']), listed))
            if len({code for pair in self._aliases for code in pair[:2]}) != 2 * len(self._aliases):
                raise ValueError('Ambiguous issuer history')
        self._rows: dict[tuple[str, int], list[dict[str, str | int | float | bool | None]]] = {}
        groups: dict[tuple[str, str], list[dict[str, int | float]]] = {}
        seen: set[tuple[str, int, int, int]] = set()
        paths = list(root.glob('*/*.json'))
        if include_revisions:
            paths.extend((root / 'revisions').glob('*/*.json'))
        for path in sorted(paths):
            table = path.parent.name
            announcement_field = announcement_fields.get(table)
            if announcement_field is None:
                raise ValueError(f'{path}: unsupported financial supplement table {table}')
            try:
                for scope, record in _read_filings(path):
                    period, secid, announced = scope['end_date'], scope['secid'], scope['ann_date']
                    _validate_publication(record.get('published_at'), announced)
                    identity = table, period, secid, announced
                    if identity in seen:
                        raise ValueError(f'duplicate filing scope {identity}')
                    seen.add(identity)
                    if ('row' in record) == ('fields' in record):
                        raise ValueError('expected exactly one filing payload, row or fields')
                    if 'fields' in record:
                        fields = record['fields']
                        if not isinstance(fields, dict) or not fields:
                            raise ValueError('expected a nonempty fields object')
                        for field, entry in fields.items():
                            self._add_field(groups, table, scope, field, entry, source=record.get('source'),
                                            published_at=record.get('published_at'))
                        continue
                    self._add_row(table, announcement_field, scope, record['row'])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f'{path}: {error}') from error

        legacy = root / 'fields.csv'
        if legacy.is_file():
            self._load_legacy_fields(legacy, announcement_fields, groups)
        for key, records in groups.items():
            frame = pd.DataFrame(records)
            frame['published_date'] = frame['published_date'].astype('Int64')
            if frame.duplicated(['secid', 'end_date', 'ann_date']).any():
                raise ValueError(f'Duplicate field supplement {key}')
            self._fields[key] = frame

    def _add_row(self, table: str, announcement_field: str, scope: _FilingScope, row: object) -> None:
        if not isinstance(row, dict):
            raise ValueError('expected a filing row object')
        if type(row.get('secid')) is not int or row['secid'] != scope['secid']:
            raise ValueError('secid does not match the filing scope as an integer')
        for field, expected in (('end_date', scope['end_date']), (announcement_field, scope['ann_date'])):
            if str(row[field]) != str(expected):
                raise ValueError(f'{field} does not match the filing scope')
        if type(row.get('update_flag')) is not int or row['update_flag'] != _UPDATE_FLAG:
            raise ValueError(f'expected update_flag {_UPDATE_FLAG}')
        if any(not isinstance(value, (str, int, float, bool, type(None))) for value in row.values()):
            raise ValueError('filing values must be scalars or null')
        self._rows.setdefault((table, scope['end_date']), []).append(row)

    def _add_field(
        self, groups: dict[tuple[str, str], list[dict[str, int | float]]],
        table: str, scope: _FilingScope, field: str, entry: object, *, source: object = None, published_at: object = None,
    ) -> None:
        if not field.isidentifier() or field in _SCOPE_FIELDS | {'_flag', 'update_flag'}:
            raise ValueError(f'invalid field name {field}')
        if not isinstance(entry, dict) or entry.keys() - {'value', 'source', 'published_at', 'vendor_ann_dates'}:
            raise ValueError(f'invalid field supplement {field}')
        evidence = entry.get('source', source)
        if not isinstance(evidence, (str, dict)) or not evidence:
            raise ValueError(f'expected source for field {field}')
        release_day = _validate_publication(entry.get('published_at') or published_at, scope['ann_date'])
        raw = entry['value']
        if raw in ('withdrawn', 'unresolved'):
            value = float('nan')
        elif type(raw) in (float, int) and math.isfinite(raw):
            value = float(raw)
        else:
            raise ValueError(f'invalid value for field {field}')
        vendor_dates = entry.get('vendor_ann_dates', [])
        if not isinstance(vendor_dates, list):
            raise ValueError('vendor_ann_dates must be an array of dates')
        for reported in vendor_dates:
            if type(reported) is not int or not _valid_date(reported) or reported < scope['end_date']:
                raise ValueError(f'invalid vendor announcement date {reported}')
            self._vendor_exclusions.setdefault((table, field), set()).add((scope['secid'], scope['end_date'], reported))
        groups.setdefault((table, field), []).append({
            'secid': scope['secid'], 'end_date': scope['end_date'], 'ann_date': scope['ann_date'],
            '_flag': _UPDATE_FLAG, field: value, 'published_date': release_day or float('nan'),
        })

    def _load_legacy_fields(
        self, path: Path, announcement_fields: dict[str, str],
        groups: dict[tuple[str, str], list[dict[str, int | float]]],
    ) -> None:
        """Read pre-JSON field corrections from older installations."""
        with path.open(encoding='utf-8') as file:
            for record in csv.DictReader(file):
                table, field, raw = record['table'], record['field'], record['value']
                if table not in announcement_fields or int(record['update_flag']) != _UPDATE_FLAG:
                    raise ValueError(f'{path}: invalid field supplement {record}')
                scope = _filing_scope({key: int(record[key]) for key in _SCOPE_FIELDS})
                vendor_dates = record.get('vendor_ann_dates')
                self._add_field(groups, table, scope, field, {
                    'value': raw if raw in ('withdrawn', 'unresolved') else float(raw),
                    'source': record['source'],
                    'published_at': record.get('published_at') or None,
                    'vendor_ann_dates': list(map(int, vendor_dates.split('|'))) if vendor_dates else [],
                })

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

    def replay_inputs(self) -> dict[str, str]:
        """Snapshot the loaded PIT inputs, excluding editorial changes to citations."""
        result = {'aliases': json.dumps(sorted(self._aliases))}
        if self.recovered is not None:
            result.update(self.recovered.inputs)
        for (table, field), frame in self._fields.items():
            columns = ['secid', 'end_date', 'ann_date', field]
            for code, period, day, value in frame[columns].itertuples(index=False, name=None):
                result[f'{table}/{field}/{code}/{period}/{day}'] = str(float(value))
        for (table, field), excluded in self._vendor_exclusions.items():
            for code, period, day in excluded:
                result[f'{table}/{field}/{code}/{period}/{day}/exclude'] = 'excluded'
        for (table, period), rows in self._rows.items():
            result[f'{table}/rows/{period}'] = json.dumps(rows, sort_keys=True)
        return result

    def reviewed_fields(self, table: str, fields: tuple[str, ...]) -> Iterator[str]:
        """Skip unreviewed inputs when constructing multi-field snapshots."""
        return (field for field in fields if (table, field) in self._fields)

    def filing_fields(self, table: str, period: int) -> tuple[str, ...]:
        """List the separately verified fields for a statement."""
        return tuple(sorted(field for (owner, field), rows in self._fields.items()
                            if owner == table and rows.end_date.eq(period).any()))

    def field_rows(self, table: str, field: str, quarters: tuple[int, ...]) -> pd.DataFrame:
        """Only include overrides for the queried field in the PIT selection."""
        rows = self._fields.get((table, field))
        if rows is None:
            return pd.DataFrame()
        return rows.loc[rows.end_date.isin(quarters)]

    def exclude_vendor_fields(self, table: str, field: str, rows: pd.DataFrame) -> pd.DataFrame:
        """Exclude only reviewed vendor dates for this field, before adding corrections."""
        excluded = self._vendor_exclusions.get((table, field))
        if not excluded:
            return rows
        days = rows.ann_date if '_vendor_order' not in rows else rows['_vendor_order'].fillna(rows.ann_date)
        keys = pd.MultiIndex.from_arrays([rows.secid, rows.end_date, days])
        return rows.loc[rows['_flag'].eq(_UPDATE_FLAG) | ~keys.isin(list(excluded))]

    def issuer_transition(self, secid: int, period: int) -> tuple[int, int, int] | None:
        """Identify both filing codes and the listing boundary for a historical review."""
        return next((entry for entry in self._aliases if secid in entry[:2] and period < entry[2]), None)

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

    def publication_events(self, table: str, quarters: tuple[int, ...]) -> pd.DataFrame:
        frames = [frame.loc[frame.end_date.isin(quarters) & frame.published_date.notna(),
                            ['secid', 'end_date', 'ann_date', 'published_date']]
                  for (source, _), frame in self._fields.items() if source == table]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True).drop_duplicates().rename(columns={'ann_date': 'available_date'})

    def events(self, table: str, quarters: tuple[int, ...]) -> list[int]:
        dates = [listed for _, _, listed in self._aliases]
        if self.recovered is not None:
            dates.extend(self.recovered.events(table, quarters))
        for (source, _), frame in self._fields.items():
            if source == table:
                dates.extend(frame.loc[frame.end_date.isin(quarters), 'ann_date'].tolist())
        return dates
