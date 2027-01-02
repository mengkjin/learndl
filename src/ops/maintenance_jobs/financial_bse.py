"""Validate the re-downloaded BSE quote baseline before financial values in the private replay overlay."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from src.data.loader import DATAVENDOR
from src.data.util.prices.supplement import read_quotes
from src.data.util.residual_labels import ResidualPolicy
from src.ops.nightly_factor_repair import Repair
from src.proj import DB, PATH
from src.shared.file_ops import file_sha256, real_tree

__all__ = ['DAYS', 'TABLES', 'affected_ids', 'freeze', 'prepare', 'verify_visible']

DAYS = (20211115, 20211116)
TABLES = ('day', 'day_val')
_SUSPENDED = {832317, 833874, 833994}
_MAPPING = 'fb66b01bbd430a28a3bb5341f7301177bd68da6347fcdc060a27f362da67a2e6'
# Seven server projections after targeted download, including unchanged statuses and 1117.
_CONTROLS = '3d4070b6baff5badbf1551c0f58184d7d2c78b36001b012028f5e0e30dd233b5'
_TRADED = {
    920000, 920010, 920021, 920030, 920039, 920047, 920077, 920089, 920090, 920092, 920145, 920146,
    920149, 920163, 920167, 920171, 920174, 920184, 920185, 920198, 920212, 920225, 920239, 920242,
    920260, 920263, 920266, 920275, 920278, 920305, 920344, 920368, 920370, 920396, 920405, 920415,
    920418, 920427, 920433, 920436, 920445, 920454, 920475, 920489, 920508, 920509, 920510, 920523,
    920553, 920566, 920599, 920640, 920642, 920670, 920675, 920680, 920682, 920726, 920729, 920735,
    920765, 920768, 920799, 920819, 920826, 920832, 920839, 920856, 920873, 920885, 920892, 920924,
    920925, 920932, 920946, 920961, 920964, 920981,
}


def affected_ids(day: int) -> set[int]:
    if day == DAYS[0]:
        return {920198, 920433, 920765}
    return _TRADED.copy() if day == DAYS[1] else set()


def _digest(data: object) -> str:
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _values(row: pd.Series) -> dict[str, float | None]:
    return {str(k): None if pd.isna(v) else (float(v) or 0.) for k, v in row.items()}


def _mapped(raw: pd.DataFrame) -> pd.DataFrame:
    if (not raw.columns.is_unique or not pd.api.types.is_integer_dtype(raw.secid)
            or raw.secid.hasnans or not raw.secid.is_unique):
        raise ValueError('Invalid physical quote grid')
    mapped = raw.set_index(DB.secid2secid(raw.secid))
    if not mapped.index.is_unique:
        raise ValueError('Ambiguous mapped BSE grid')
    return mapped


def _source(base: Path, key: str, day: int) -> Path:
    return real_tree(base / DB.DBPath.PathExact('trade', key, day).relative_to(PATH.data))


def freeze(baseline: Path, asof: int, policy: ResidualPolicy, delta: dict[str, list[int]]) -> dict:
    """Check controls before approval and again on resume and acceptance, independently of the upper layer."""
    if file_sha256(real_tree(PATH.resource / 'default_data/mapping/code/secid.json')) != _MAPPING:
        raise ValueError('Changed BSE mapping')
    if (asof < 20270102 or policy != ResidualPolicy.HOLDING
            or any(affected_ids(d).intersection(delta.get(str(d), ())) for d in DAYS)):
        raise ValueError('Incompatible BSE review date, holding policy or adjustment grid')
    roster = affected_ids(DAYS[-1]) | _SUSPENDED
    controls, hashes = {}, {}
    previous = None
    for day in (*DAYS, 20211117):
        tables = {}
        for key in ((*TABLES, 'day_limit') if day in DAYS else ('day',)):
            path = _source(baseline / 'data', key, day)
            item = f'{key}/{day}'
            hashes[item] = file_sha256(path)
            raw = read_quotes(day, path=path)
            mapped = _mapped(raw)
            selected = mapped.loc[mapped.index.isin(roster)].sort_index()
            controls[item] = [[int(str(sid)), _values(row)] for sid, row in selected.iterrows()]
            if not _TRADED.issubset(mapped.index):
                raise ValueError(f'Missing downloaded BSE rows at {item}')
            tables[key] = mapped.loc[sorted(roster - _SUSPENDED)]
        quotes = tables['day']
        if day in DAYS:
            valuation = tables['day_val']
            if (not valuation.close.eq(quotes.close).all() or not valuation.secid.eq(quotes.secid).all()
                    or not tables['day_limit'].secid.eq(quotes.secid).all()):
                raise ValueError('Inconsistent BSE valuation or limit grid')
        if previous is not None and not previous.close.eq(quotes.preclose).all():
            raise ValueError(f'Broken BSE close continuity at {day}')
        previous = quotes
    if _digest(controls) != _CONTROLS:
        raise ValueError('BSE originals differ from audited server inputs')
    return dict(version='bse_download_202111_v2', mapping=_MAPPING, controls=_CONTROLS, inputs=hashes, dates=list(DAYS))


def verify_visible(baseline: Path, data: Path, *, allow_adjusted: bool = True) -> None:
    """Workers and the coordinator must see the same physical BSE rows, including after adjfactor."""
    roster = sorted(affected_ids(DAYS[-1]))
    for day in DAYS:
        for key in TABLES:
            expected = read_quotes(day, path=_source(baseline / 'data', key, day))
            actual = read_quotes(day, path=_source(data, key, day))
            if key == 'day' and allow_adjusted:
                # Other stocks may have entered the later adjfactor stage.
                pd.testing.assert_frame_equal(actual.drop(columns='adjfactor'), expected.drop(columns='adjfactor'),
                                              check_exact=True)
                pd.testing.assert_frame_equal(_mapped(actual).loc[roster], _mapped(expected).loc[roster], check_exact=True)
            else:
                pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def prepare(ledger_for, run_stage, plan: str) -> None:
    """Publish the four inputs before inventory. A resumed adjfactor publication must never be reset."""
    from src.data.loader.financial_versions import verified_replay_mounts
    from src.ops.financial_version_replay import _ADJUSTED_BASE, _frozen_admission
    from .financial_pit import _publish
    from .financial_price_dependents import _isolated

    ledger: Repair = ledger_for('bse')
    guard = _isolated(ledger)
    scope = _frozen_admission(guard.admission)['returns']
    if (not verified_replay_mounts() or not (guard.root / 'operator-start.json').is_file()
            or scope['plan'] != plan or scope['bse'].get('controls') != _CONTROLS):
        raise ValueError('Missing manual BSE admission')
    expected = {f'{k}/{d}' for d in DAYS for k in TABLES}
    if not ledger.read('complete', 'bse') and ledger_for('inventory').read('scope', 'cutoff') is not None:
        raise ValueError('Cannot insert BSE inputs after inventory')

    def install(progress: Repair) -> None:
        prior = progress.read('scope', 'inputs')
        if prior is None:
            if progress.receipts('installed'):
                raise ValueError('Missing BSE installation scope')
            progress.mark('scope', 'inputs', scope['bse'])
        elif prior != scope['bse']:
            raise ValueError('Changed BSE installation scope')
        for day in DAYS:
            for key in TABLES:
                item = f'{key}/{day}'
                if progress.read('installed', item):
                    continue
                guard(item=item)
                frame = read_quotes(day, path=_source(_ADJUSTED_BASE / 'data', key, day))
                _publish(progress, frame, 'trade', key, day)
                pd.testing.assert_frame_equal(read_quotes(day, path=DB.path('trade', key, day)), frame, check_exact=True)
                progress.mark('installed', item)

    if (not run_stage('bse', install) or ledger.read('scope', 'inputs') != scope['bse']
            or ledger.receipts('installed') != dict.fromkeys(expected, True)):
        raise ValueError('Incomplete BSE input stage')
    DATAVENDOR.clear_all()
    verify_visible(_ADJUSTED_BASE, PATH.data, allow_adjusted=ledger_for('values').read('complete', 'values') is True)
