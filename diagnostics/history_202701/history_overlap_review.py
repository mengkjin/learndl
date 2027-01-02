"""Review the frozen first240 publication, legacy adjustment controls and Beijing quote breaks."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.data.util.prices.supplement import AdjfactorBook, row_digest
from src.ops.patch_ledger import git
from src.proj import Logger, PATH

__all__ = ['audit']

# This evidence concerns a single historical publication. A new baseline needs a fresh review.
_FILES = {
    '20270101_first240/scope.zip': 'df5f3b583344c75a2319e5a0728613d638fd9e392b13d2288931aa66b9e39463',
    '20270101_tushare_279/snapshot.zip': 'c6d8011e642a1ab6b1cc7b27a0d3fabd80070c13008d8e02b78640404de8ed38',
    '20270101_tushare_279/inventory.csv': '84455ca17a971afbbb3f117bb8cf31e54b4fa7c870fa78bcad739d525065cb04',
    '20270101_tushare_279/Tushare_adj_factor_257.zip': '3e438da48022b750336bb0e3ae17afeb52bc4a96a321108bd2ecd1f25761cd6a',
    '20270101_second/direct.csv': '315a996ca161784e305cdc4ecbd3b737eb5635c2d2cf1eee5bf400c1648fd951',
    '20261231_v1/daily.csv': '5025ad55d0915adb60e7820412742daca59d9f3bbb16e9e4abc8869038df4cd5',
}
_PROJECTION = 'adf0ffe81abac9df5134add6c63ddc7bb3c80dde4b4509385591ffa0ea5376fc'
_CONTROLS = 'f0e794820957264ec12ef5ccfc72d8d12d340cb310ea6802a7137624ad3f465c'
_BOOK = '0c9e270d737f1dad9b7e0f532b45301b69af490011d3927a21c8f629e0c90fa1'


def _verified(path: Path, digest: str) -> BytesIO:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'Evidence drift at {path}')
    return BytesIO(raw)


def _unique(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if frame.duplicated(columns).any():
        raise ValueError(f'Duplicate keys for {columns}')
    return frame.set_index(columns)


def _vendor(archive: BytesIO, inventory: pd.DataFrame) -> pd.DataFrame:
    frames = []
    with ZipFile(archive) as bundle:
        for _, row in inventory.iterrows():
            payload = bundle.read(row['archive_path'])
            if sha256(payload).hexdigest() != row['sha256']:
                raise ValueError('Vendor extract drift')
            data = pd.read_csv(BytesIO(payload), float_precision='round_trip')
            if len(data) != row['rows'] or not data.ts_code.eq(row['ts_code']).all():
                raise ValueError('Inconsistent vendor series')
            if not data.empty:
                frames.append(data.assign(sid=int(row['sid'])))
    return _unique(pd.concat(frames).rename(columns={'trade_date': 'day'}), ['sid', 'day'])


def _basis(kind: str, old_prior: float, new_prior: float, known: float, published: float) -> str:
    """Separate exact equality, proportional changes and small but genuine precision differences."""
    if known == published:
        return 'same_target'
    if not all(np.isfinite(v) and v > 0 for v in (old_prior, new_prior, known, published)):
        return 'check_missing_anchor'
    if np.isclose(new_prior / old_prior, published / known, atol=0, rtol=1e-12):
        return 'same_ratio_new_basis'
    if kind == 'B2' and abs((published / new_prior) / (known / old_prior) - 1) < .0002:
        return 'different_basis_near_ratio'
    return 'check_ratio'


def _check_live(record: pd.Series, observed: pd.Series, sid: int, date: int) -> str:
    raw = int(record.secid)
    expected = row_digest(date, raw, sid, record.published, record.preclose, record.close, record.status)
    current = row_digest(date, raw, sid, observed.adjfactor, observed.preclose, observed.close, observed.status)
    if expected != current:
        raise ValueError(f'Published row drift {sid}/{date}')
    return current


def _review(history: pd.DataFrame, book: AdjfactorBook, live: pd.DataFrame) -> pd.DataFrame:
    def quote(key: tuple[int, int]) -> pd.Series:
        record = history.loc[key]
        if not isinstance(record, pd.Series):
            raise ValueError('Expected a unique observation')
        return record

    rows = []
    controls: dict[tuple[int, int], str] = {}
    for day in book.dates(asof=20270102):
        for sid, entry in book.select(day, asof=20270102).items():
            key = (sid, day)
            if key not in history.index or pd.isna(history.at[key, 'fresh']):
                continue
            if not entry.prior:
                raise ValueError('No prior quote')
            references = [(day, entry.raw, entry.digest), entry.prior,
                          (entry.recovery, entry.recovery_raw, entry.recovery_digest)]
            if entry.anchor and entry.anchor != entry.prior:
                references.append(entry.anchor)
            for date, raw, digest in references:
                record = quote((sid, date))
                actual = row_digest(date, raw, sid, record.adjfactor, record.preclose, record.close, record.status)
                if int(record.secid) != raw or actual != digest:
                    raise ValueError(f'Unmatched quote or control {entry.case}/{date}')
                cell = live.loc[(raw, date)]
                if not isinstance(cell, pd.Series):
                    raise ValueError('Expected a unique current control')
                controls[sid, date] = _check_live(record, cell, sid, date)
            old = quote(key)
            pd0 = entry.prior[0]
            ad = (entry.anchor or entry.prior)[0]
            prior = quote((sid, pd0))
            anchor = quote((sid, ad))
            recovery = quote((sid, entry.recovery))
            if old.adj_factor != old.fresh or old.fresh != recovery.published or recovery.adjfactor != entry.value:
                raise ValueError(f'Unresolved vendor or recovery basis {entry.case}/{day}')
            rows.append(dict(case=entry.case, kind=entry.case.split('-')[0], sid=sid, raw=entry.raw,
                             day=day, original=entry.original, reviewed=entry.value, published=old.fresh,
                             original_digest=entry.digest, prior=pd0, prior_before=prior.adjfactor,
                             prior_after=prior.published, prior_digest=entry.prior[2], anchor=ad,
                             anchor_before=anchor.adjfactor, anchor_after=anchor.published,
                             anchor_digest=(entry.anchor or entry.prior)[2], recovery=entry.recovery,
                             published_digest=controls[key], published_anchor_digest=controls[sid, ad],
                             published_prior_digest=controls[sid, pd0],
                             published_recovery_digest=controls[sid, entry.recovery],
                             recovery_before=recovery.adjfactor, recovery_after=recovery.published,
                             recovery_digest=entry.recovery_digest, recovery_raw=entry.recovery_raw,
                             prior_raw=entry.prior[1], anchor_raw=(entry.anchor or entry.prior)[1],
                             vendor=old.adj_factor, vendor_prior=prior.adj_factor, vendor_recovery=recovery.adj_factor,
                             basis_bp=(old.fresh / entry.value - 1) * 10000,
                             rounded_3dp=Decimal(str(old.fresh)).quantize(Decimal('.001'), rounding=ROUND_HALF_UP)
                             == Decimal(str(entry.value))))
    if len(controls) != len(live):
        raise ValueError('Unexpected control scope')
    result = pd.DataFrame(rows).sort_values(['case', 'day'])
    totals = []
    for case, group in result.groupby('case'):
        r = group.iloc[0]
        series = history.loc[int(r.sid)].sort_index()
        span = series.loc[r.prior:r.recovery]
        if list(span.index[1:-1]) != list(group.day) or not group.published.eq(r.published).all():
            raise ValueError(f'Incomplete event span {case}')
        pre_ratio = span.preclose / span.close.shift()
        old_factor = span.adjfactor.fillna(1).copy()
        legacy = old_factor.copy()
        legacy.iloc[1:-1] = r.reviewed
        anchored = legacy.copy()
        anchored.iloc[0] = r.anchor_before
        mixed = span.published.copy()
        mixed.iloc[1:-1] = r.reviewed

        def peak(factors: pd.Series) -> float:
            return float(((factors / factors.shift() * pre_ratio - 1) * 10000).abs().max())

        totals.append(dict(case=case, first=int(r.day), last=int(group.day.max()), count_keys=len(group),
                           category=_basis(r.kind, r.anchor_before, r.anchor_after, r.reviewed, r.published),
                           original_peak_bp=peak(old_factor), legacy_peak_bp=peak(legacy),
                           prior_close=span.close.iloc[0], event_reference=span.preclose.iloc[1],
                           prior_3dp=Decimal(str(r.prior_after)).quantize(Decimal('.001'), rounding=ROUND_HALF_UP)
                           == Decimal(str(r.prior_before)),
                           anchored_peak_bp=peak(anchored), published_peak_bp=peak(span.published),
                           mixed_peak_bp=peak(mixed),
                           ratio_change_bp=(r.published / r.anchor_after / (r.reviewed / r.anchor_before) - 1) * 10000,
                           prior_version_matches=r.prior_after == r.vendor_prior,
                           recovery_version_matches=r.recovery_after == r.vendor_recovery))
    result = result.merge(pd.DataFrame(totals), on='case', validate='many_to_one')
    result['review_question'] = result.category.map({
        'same_target': 'Confirm source now covers the same target and verify all controls',
        'same_ratio_new_basis': 'Review retirement of the old absolute level on the new basis',
        'different_basis_near_ratio': 'Review refreshed full span and corporate action terms together',
    }).fillna('Escalate for new evidence')
    return result


def _compare_quotes(quotes: pd.DataFrame) -> pd.DataFrame:
    """Contrast a complete, ordered refreshed series with the two stored quote versions."""
    if quotes.duplicated(['sid', 'day']).any():
        raise ValueError('Duplicate quote')
    q = quotes.sort_values(['sid', 'day']).copy()
    prev = q.groupby('sid').close.shift()
    if not (prev.isna() | q.pre_close.eq(prev)).all() or not q.vol.gt(0).all():
        raise ValueError('Broken refreshed chain or missing volume')
    if not np.isclose(q.close / q.pre_close - 1, q.pct_chg / 100, atol=5.1e-7, rtol=0).all():
        raise ValueError('Inconsistent return')
    q['category'] = np.select([q.stored_close.isna(), q.stored_close.ne(q.close)],
                              ['absent_day', 'different_close'], default='boundary')
    q['volume_delta_shares'] = (q.vol * 100 - q.volume * 1000).round()
    q['close_return_delta_bp'] = (q.close - q.stored_close) / q.pre_close * 10000
    q['old_chain_gap_bp'] = (q.pre_close / q.groupby('sid').stored_close.shift() - 1) * 10000
    return q


def _beijing(direct: pd.DataFrame, live: dict, history: pd.DataFrame, vendor: pd.DataFrame,
             days: list[int]) -> pd.DataFrame:
    direct = direct[direct.ts_code.str.endswith('.BJ') & direct.trade_date.ge(20211027)].copy()
    direct['sid'] = direct.ts_code.str[:6].astype(int)
    quotes = _unique(direct.rename(columns={'trade_date': 'day'}), ['sid', 'day'])
    actual = pd.DataFrame(live['rows'])
    day = _unique(actual[actual.source == 'day'], ['sid', 'day'])
    value = _unique(actual[actual.source == 'day_val'], ['sid', 'day'])
    if not day.index.isin(quotes.index).all() or not value.index.isin(quotes.index).all():
        raise ValueError('Unmatched live evidence')
    quotes = quotes.join(day[['secid', 'close', 'preclose', 'volume', 'high', 'low', 'adjfactor']].rename(
        columns={'close': 'stored_close', 'secid': 'raw'}))
    quotes = quotes.join(value[['close', 'total_mv', 'total_share']].rename(columns={'close': 'valuation_close'}))
    quotes['implied_close'] = quotes.total_mv / quotes.total_share
    quotes['fresh_factor'] = vendor.adj_factor.reindex(quotes.index)
    prior = history.reindex(quotes.index)
    if not np.allclose(prior.published, quotes.adjfactor, equal_nan=True, atol=0, rtol=0):
        raise ValueError('Current factors disagree with reconstructed publication')
    listing = _unique(pd.DataFrame(live['description']), ['secid'])
    quotes = quotes.reset_index().join(listing, on='sid')
    for sid, group in quotes.groupby('sid'):
        expected = [d for d in days if (20211027 if sid == 920765 else 20211115) <= d <= 20211117]
        if sorted(group.day) != expected or group.fresh_factor.isna().any() or group.fresh_factor.nunique() != 1:
            raise ValueError(f'Check calendar or adjustment event {sid}')
    comparison = _compare_quotes(quotes)
    comparison['review_question'] = comparison.category.map({
        'absent_day': 'Check missing quote and valuation coverage under both codes',
        'different_close': 'Verify complete daily price, volume, turnover and valuation version',
        'boundary': 'Verify series continuity including prior close and volume',
    })
    return comparison


def audit() -> Path:
    """Export evidence only, with no publication decisions or reusable approvals."""
    base = PATH.rslt_custom / 'adjfactor_governance'
    out = PATH.rslt_custom / 'history_governance' / 'overlap'
    inputs = {Path(name).name: _verified(base / name, digest) for name, digest in _FILES.items()}
    # Reproduce the historical decision without restoring the superseded rows to the live book.
    frozen = git(PATH.main, 'show', 'db6b6acce98ccd697139f90af258cf43ffdc73d9:.resources/default_data/supplement/adjfactor/records.json')
    book = AdjfactorBook(content=frozen)
    if book.digest != _BOOK:
        raise ValueError('This audit requires the original pre-reconciliation book')
    with ZipFile(inputs['scope.zip']) as z:
        published = pd.read_csv(z.open('day.csv'), float_precision='round_trip')
    with ZipFile(inputs['snapshot.zip']) as z:
        history = pd.read_feather(BytesIO(z.read('day'))).rename(columns={'mapped': 'sid'})
    vendor = _vendor(inputs['Tushare_adj_factor_257.zip'], pd.read_csv(inputs['inventory.csv']))
    history = _unique(history, ['sid', 'day']).join(vendor[['adj_factor']])
    ledger = _unique(published, ['sid', 'day'])
    before = history.reindex(ledger.index)
    if (not before.secid.eq(ledger.raw).all() or not before.adj_factor.eq(ledger.fresh).all()
            or not np.allclose(before.adjfactor, ledger.adjfactor, equal_nan=True, atol=0, rtol=0)):
        raise ValueError('Published scope, quote keys or adjustment source differ')
    history = history.join(ledger[['fresh']])
    history['published'] = history.fresh.fillna(history.adjfactor)
    live = json.load(_verified(out / 'controls.json', _CONTROLS))
    controls = _unique(pd.DataFrame(live['rows']), ['secid', 'day'])
    detail = _review(history, book, controls)
    cases = json.loads(frozen)['cases']
    evidence_rows = []
    for item in cases:
        if item['status'] != 'confirmed':
            continue
        facts = item['evidence']
        implementation = facts.get('implementation', {})
        evidence_rows.append(dict(case=item['case'], action=facts.get('action', facts['kind']),
                                  implementation_day=implementation.get('day'), title=implementation.get('title'),
                                  url=implementation.get('url'), followup=facts.get('followup', {}).get('url'),
                                  approved_from=item['decision']['approved_from']))
    detail = detail.merge(pd.DataFrame(evidence_rows), on='case', validate='many_to_one')
    events = detail.drop_duplicates('case').copy()
    projection = json.load(_verified(out / 'bse_projection.json', _PROJECTION))
    quotes = _beijing(pd.read_csv(inputs['direct.csv']), projection, history, vendor,
                      pd.read_csv(inputs['daily.csv']).date.tolist())
    if (len(events), len(detail), len(quotes), len(controls)) != (253, 2299, 163, 2811):
        raise ValueError('Incomplete frozen sample')
    folder = out / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True, exist_ok=False)
    detail.to_csv(folder / 'overlap_keys.csv', index=False)
    events.drop(columns=['day', 'original', 'original_digest', 'published_digest']).to_csv(folder / 'events.csv', index=False)
    quotes.to_csv(folder / 'beijing.csv', index=False)
    evidence = dict(inputs=_FILES, book=book.digest, projection=_PROJECTION, formal_approval=False,
                    control_digest=_CONTROLS, checked=len(controls), published=len(published), cases=len(events), overlap=len(detail),
                    classifications=detail.groupby(['category', 'kind']).size().reset_index(name='keys').to_dict('records'),
                    quote_counts=quotes.category.value_counts().to_dict())
    (folder / 'summary.json').write_text(json.dumps(evidence, indent=2))
    return folder


if __name__ == '__main__':
    Logger.stdout(str(audit()))
