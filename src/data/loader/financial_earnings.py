"""Identify reviewed vendor profit rows without backdating disclosures or computing replacement values."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import StringIO
import json
from math import isfinite

import numpy as np
import pandas as pd

from src.proj import PATH

__all__ = ['earnings_baseline', 'earnings_review', 'identify_profit_rows', 'reviewed_profit_row']

_PAIR = ('ebit', 'ebitda')


@dataclass(frozen=True)
class _Decision:
    rule: str
    start: int
    fields: tuple[str, ...]
    chosen: str
    alternate: str
    cash_rows: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Review:
    digest: str
    decisions: dict[tuple[int, int, int], _Decision]
    effective: dict[str, int]
    sources: frozenset[tuple[int, str, str]]


def _load_review(filename: str, expected: tuple[int, int], *, prelisting: bool = False) -> _Review:
    content = (PATH.resource / 'default_data/mapping/financial' / filename).read_bytes()
    decisions = {}
    effective = {}
    sources = set()
    for row in csv.DictReader(StringIO(content.decode('utf-8-sig'))):
        stock, period, day = (int(row[name]) for name in ('secid', 'end_date', 'f_ann_date'))
        key = stock, period, day
        listed = int(row['list_date'])
        rule = row['rule']
        fields = tuple(row['fields'].split('|'))
        cash_rows = tuple(sorted(filter(None, row.get('cash_rows', '').split('|'))))
        if (key in decisions or not 0 < period <= day or not 0 < listed
                or fields not in (('ebit',), ('ebitda',), _PAIR)
                or rule not in ('latest', 'alias', 'complement', 'bank', 'futures')
                or (period < listed) != (rule in ('latest', 'alias', 'complement'))
                or (prelisting and (rule != 'complement' or not cash_rows or day >= listed))
                or row['chosen'] == row['alternate']):
            raise ValueError(f'Invalid financial earnings review: {key}')
        start = max(listed, day)
        decisions[key] = _Decision(rule, start, fields, row['chosen'], row['alternate'], cash_rows)
        for code in (row['code'], row['other_code']):
            sources.add((period, code, str(day)))
        for field in fields:
            effective[f'income/{field}/{stock}/{period}/{day}'] = start
    if (len(decisions), len(effective)) != expected:
        raise ValueError(f'Incomplete earnings review: {filename}')
    return _Review(sha256(content).hexdigest(), decisions, effective, frozenset(sources))


@lru_cache(maxsize=1)
def earnings_baseline() -> _Review:
    """Retain the v0.8.10 fingerprint for its frozen 422-key scope."""
    return _load_review('earnings_20261226.csv', (231, 422))


@lru_cache(maxsize=1)
def earnings_review() -> _Review:
    """Bind selection and parallel replay to both disjoint parts of the review."""
    baseline = earnings_baseline()
    extra = _load_review('earnings_20261226_prelisting.csv', (5, 7), prelisting=True)
    if baseline.decisions.keys() & extra.decisions.keys():
        raise ValueError('Prelisting review replaces a previously reviewed filing')
    digest = sha256((baseline.digest + extra.digest).encode()).hexdigest()
    return _Review(digest, baseline.decisions | extra.decisions, baseline.effective | extra.effective,
                   baseline.sources | extra.sources)


def _row_digest(row: dict) -> str:
    """Ignore storage coordinates and null padding when combining quarterly partitions."""
    values = {}
    for name, value in row.items():
        if name in ('secid', 'end_date', 'date') or pd.isna(value):
            continue
        values[name] = str(value) if name == 'ts_code' else float(value)
    return sha256(json.dumps(values, sort_keys=True, allow_nan=False).encode()).hexdigest()


def identify_profit_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Fingerprint candidate source lines before the field projection drops other business columns."""
    if not {'ts_code', 'f_ann_date', 'ann_date', 'update_flag', 'ebit', 'ebitda'}.issubset(raw):
        return raw
    review = earnings_review()
    mask = raw.ts_code.isin({code for _, code, _ in review.sources})
    mask &= raw.index.isin({period for period, _, _ in review.sources})
    candidates = raw.loc[mask, ['ts_code', 'f_ann_date']].itertuples(name=None)
    mask.loc[mask] = np.fromiter(((period, code, str(day)) in review.sources
                                  for period, code, day in candidates), dtype=bool)
    if not mask.any():
        return raw
    signatures = []
    for row in raw.loc[mask].to_dict('records'):
        try:
            signatures.append(_row_digest(row))
        except (TypeError, ValueError):
            signatures.append('')
    result = raw.copy(deep=False)
    result['_profit_row'] = ''
    result.loc[mask, '_profit_row'] = signatures
    return result


def _cash_rows_match(row: pd.Series, cash: pd.DataFrame, expected: tuple[str, ...]) -> bool:
    """Verify the reviewed same-version consolidated cash-flow witnesses, including omitted fields."""
    if not {'ts_code', 'f_ann_date', 'report_type'}.issubset(cash):
        return False
    same = cash.loc[cash.ts_code.eq(row.ts_code) & cash.f_ann_date.astype(str).eq(str(int(row.ann_date)))
                    & cash.report_type.astype(str).eq('1')]
    if len(same) != len(expected):
        return False
    try:
        return tuple(sorted(_row_digest(line) for line in same.to_dict('records'))) == expected
    except (TypeError, ValueError):
        return False


def _financial_template_matches(row: pd.Series, cash: pd.DataFrame, rule: str) -> bool:
    """Recheck the same-day cash evidence for the three listed financial issuers."""
    fields = ['depr_fa_coga_dpba', 'amort_intang_assets', 'lt_amort_deferred_exp', 'use_right_asset_dep']
    if not {'ts_code', 'ann_date', 'f_ann_date', 'report_type', 'comp_type', 'update_flag',
            'prov_depr_assets', *fields}.issubset(cash):
        return False
    day = str(int(row.ann_date))
    same = cash.loc[cash.ts_code.eq(row.ts_code) & cash.f_ann_date.astype(str).eq(day)]
    if (len(same) != 2 or not same.ann_date.astype(str).eq(day).all()
            or not same.report_type.astype(str).eq('1').all()):
        return False
    kinds = set(zip(same.comp_type.astype(str), same.update_flag.astype(str), strict=True))
    if rule == 'bank':
        if (kinds != {('2', '0'), ('2', '1')} or same.prov_depr_assets.isna().any()
                or not same.prov_depr_assets.eq(row.assets_impair_loss).all()
                or same.use_right_asset_dep.notna().any()):
            return False
        fields.remove('use_right_asset_dep')
    else:
        if kinds != {('1', '0'), ('7', '0')} or same.lt_amort_deferred_exp.notna().any():
            return False
        fields.remove('lt_amort_deferred_exp')
    amounts = same[fields].apply(pd.to_numeric, errors='coerce')
    if amounts.isna().any().any() or amounts.lt(0).any().any() or len(amounts.drop_duplicates()) != 1:
        return False
    spread = float(amounts.iloc[0].sum())
    return isfinite(spread) and spread > 0 and abs(row.ebitda - row.ebit - spread) <= .005


def reviewed_profit_row(group: pd.DataFrame, field: str, date: int, history: pd.DataFrame,
                        cash: pd.DataFrame) -> pd.DataFrame:
    """Resolve only a still-blocked pair at the reviewed top priority and effective boundary."""
    if len(group) != 2 or '_profit_row' not in group:
        return group
    first = group.iloc[0]
    key = int(first.secid), int(first.end_date), int(first.ann_date)
    decision = earnings_review().decisions.get(key)
    if (decision is None or date < decision.start or field not in decision.fields
            or set(group['_profit_row']) != {decision.chosen, decision.alternate}):
        return group
    chosen = group.loc[group['_profit_row'].eq(decision.chosen)]
    if chosen[field].isna().any():
        return group
    if decision.rule == 'complement':
        # A number in an earlier effective version makes a subsequent blank ambiguous.
        earlier = history.loc[history.ann_date.lt(key[2])]
        if earlier[list(decision.fields)].notna().any().any():
            return group
        if decision.cash_rows and not _cash_rows_match(chosen.iloc[0], cash, decision.cash_rows):
            return group
    if decision.rule in ('bank', 'futures') and not _financial_template_matches(chosen.iloc[0], cash, decision.rule):
        return group
    return chosen
