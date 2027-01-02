"""Offline cross-check of the November 2021 BSE quote versions, with no market writes."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.proj import Logger, PATH
from diagnostics.history_202701.history_overlap_review import _unique, _verified

__all__ = ['audit']

_LOCAL = '1eb40c77a48be2551522dd578dd41c2243c6e2e60af9ffe653da5b977ff2067e'
_SERVER = '164456efe7e234bf27425c36a84f08d8213f15b01b698250bcd86e2511c1f049'
_JS = '77af9a886bb96aa14328e16ec647061b5d1624010de6eb1eb03e81ada23cffa0'
_MAPPING = 'fb66b01bbd430a28a3bb5341f7301177bd68da6347fcdc060a27f362da67a2e6'
_LIST = '60c0f683cd45030c6f7b33e2c828d154842590f9b240ae9fc39e60549f51590c'
_DIRECT = '315a996ca161784e305cdc4ecbd3b737eb5635c2d2cf1eee5bf400c1648fd951'
_PREVIOUS = '1c6b967db3d0b9191ad3de6f8415c9b56a17777a0382ec2478cd990e2391ee9d'


def _read(data: BytesIO, mapping: dict[str, int]) -> dict[tuple[str, int], pd.DataFrame]:
    tables: dict[tuple[str, int], pd.DataFrame] = {}
    for line in data:
        obj = json.loads(line)
        if isinstance(obj, list):
            continue  # Directory inventories have no quote observations.
        key = obj['p'], int(obj['d'])
        if key in tables:
            raise ValueError(f'Duplicate partition {key}')
        frame = pd.DataFrame(obj['rows'])
        if not frame.empty:
            frame['sid'] = frame.secid.map(lambda x: mapping.get(str(x), x))
            frame = _unique(frame, ['sid']).sort_index()
        tables[key] = frame
    return tables


def _day(day: int, roster: pd.Index, quotes: pd.DataFrame, val: pd.DataFrame, limits: pd.DataFrame) -> pd.DataFrame:
    """Check overlapping evidence. Do not infer missing quotes from limit prices."""
    if (not limits.index.equals(roster) or not quotes.index.equals(val.index)
            or not quotes.index.isin(roster).all() or not quotes.close.equals(val.close)):
        raise ValueError('Quote, valuation or limit roster mismatch')
    if (not np.allclose(quotes.amount / quotes.volume, quotes.vwap, atol=1e-9, rtol=0)
            or not np.allclose(quotes.volume * 1e5 / val.float_share, val.turnover_rate, atol=.00005, rtol=0)
            or not np.allclose(val.total_mv / val.total_share, val.close, atol=1e-7, rtol=0)):
        raise ValueError('Inconsistent volume, amount, capitalization or turnover')
    mid = ((limits.up_limit + limits.down_limit) / 2).round(2)
    if day in (16, 17, 18) and not quotes.preclose.eq(mid.reindex(quotes.index)).all():
        raise ValueError('Unexpected limit midpoint mismatch')
    frame = limits[['secid']].rename(columns={'secid': 'raw'}).assign(mid=mid)
    cols = ['open', 'high', 'low', 'close', 'volume', 'amount', 'preclose', 'status', 'adjfactor']
    frame = frame.join(quotes[cols]).join(val[['turnover_rate', 'float_share']])
    return frame.add_prefix(f'd{day}_')


def _classify(report: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    if not fresh.index.is_unique or not fresh.index.isin(report.index).all():
        raise ValueError('Invalid direct quote keys')
    if not report.d17_preclose.reindex(fresh.index).eq(fresh.close).all():
        raise ValueError('Fresh close does not match the next quote')
    out = report.join(fresh[['close', 'vol']].rename(columns={'close': 'direct_close', 'vol': 'direct_lots'}))
    out['direct_volume_delta'] = (out.direct_lots * 100 - out.d16_volume * 1000).round()
    out['hybrid_turnover_pct'] = out.direct_lots * 10000 / out.d16_float_share
    out['hybrid_vwap'] = out.d16_amount / (out.direct_lots / 10)
    out['category'] = np.select(
        [out.d17_close.isna(), out.d16_close.isna(), out.d16_close.eq(out.d17_preclose), out.direct_close.isna()],
        ['unresolved_transfer', 'check_missing', 'check_volume', 'additional_break'],
        default='verified_close_break')
    return out


def audit() -> Path:
    """Reproduce a single frozen evidence set. Never issue a production approval."""
    folder = PATH.rslt_custom / 'history_governance' / 'bse_sources'
    source = PATH.rslt_custom / 'adjfactor_governance'
    mapping = json.load(_verified(folder / 'mapping.json', _MAPPING))
    local = _read(_verified(folder / 'local.jsonl', _LOCAL), mapping)
    live = _read(_verified(folder / 'server.jsonl', _SERVER), mapping)
    js = _read(_verified(folder / 'js.jsonl', _JS), mapping)
    desc = _unique(pd.read_csv(_verified(folder / 'bse_listing.csv', _LIST)), ['secid']).sort_index()
    if len(desc) != 81 or not desc.exchange_name.eq('BSE').all() or len(local) != 72 or len(js) != 18:
        raise ValueError('Incomplete BSE source coverage')
    if local.keys() != live.keys() or any(not part.empty for part in js.values()):
        raise ValueError('Unexpected partition coverage')
    for key, part in local.items():
        pd.testing.assert_frame_equal(part.drop(columns='adjfactor', errors='ignore'),
                                      live[key].drop(columns='adjfactor', errors='ignore'), check_exact=True)
        name, date = key
        if (name == 'day_moneyflow' or date <= 20211112 and key != ('day', 20211027)) and not part.empty:
            raise ValueError(f'Unexpected historical coverage {key}')
    report = desc[['sec_name', 'list_dt', 'delist_dt']].rename_axis('sid')
    for day in (15, 16, 17, 18):
        date = 20211100 + day
        report = report.join(_day(day, desc.index, live['day', date], live['day_val', date], live['day_limit', date]))
    direct = pd.read_csv(_verified(source / '20270101_second/direct.csv', _DIRECT))
    direct = direct.loc[direct.trade_date.eq(20211116) & direct.ts_code.str.endswith('.BJ')].copy()
    direct['sid'] = direct.ts_code.str[:6].astype(int)
    report = _classify(report, _unique(direct, ['sid']))
    previous = pd.read_csv(_verified(source / '20261231_v1/transitions.csv', _PREVIOUS))
    prev = previous.loc[previous.date.eq(20211117) & previous.secid.isin(desc.index)].set_index('secid')
    report['frozen_preclose_evidence'] = report.index.isin(prev.index)
    if (len(prev) != 46 or not report.loc[prev.index, 'd16_close'].eq(prev.lastclose).all()
            or not report.loc[prev.index, 'd17_preclose'].eq(prev.preclose).all()):
        raise ValueError('Previous server evidence mismatch')
    counts = report.category.value_counts().to_dict()
    if counts != dict(verified_close_break=49, additional_break=7, check_volume=19, check_missing=3, unresolved_transfer=3):
        raise ValueError('Unexpected BSE cohort')
    output = folder / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(exist_ok=False)
    report.to_csv(output / 'scope.csv')
    (output / 'summary.json').write_text(json.dumps(dict(counts=counts, formal_approval=False), indent=2))
    return output


if __name__ == '__main__':
    Logger.stdout(str(audit()))
