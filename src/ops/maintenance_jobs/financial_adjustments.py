"""Stage reviewed quote shadows and rebuild their dependents only in the manual replay overlay."""
from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from functools import partial
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.data.loader import DATAVENDOR
from src.data.transform.multi_kline import MultiKlineUpdater, nday_kline
from src.data.util.prices.adjusted import calc_adjprice
from src.data.util.prices.listing import build_listing_prices
from src.data.util.prices.supplement import AdjfactorBook, read_quotes
from src.ops.nightly_factor_repair import Repair
from src.proj import DB, Load, PATH
from src.res.derived.alpha158 import Alpha158Updater
from src.res.derived.custom_index import MicroCap_400
from src.res.factor.defs.stock.level0.behavior import correlation_vp, momentum_pead

from .adjfactor_handoff import AdjfactorStep
from .financial_pit import _publish

__all__ = ['PRICE_FACTORS', 'PRICE_BLOCKS', 'review_scope', 'reviewed_quotes', 'outputs', 'make_step']

PRICE_FACTORS = ('anndt_phigh', *momentum_pead.__all__, *correlation_vp.__all__, 'mom_phigh1m',
                 'atr_1m', 'price_weivol1m', 'mif_1m', 'mom_1m_intraday', 'mom_1m_overnight', 'mom_new1m')
PRICE_BLOCKS = ('day', 'dayohlcv', 'week', 'market', 'y_raw5')
_INDEX = 'index_daily_custom/microcap_400'
_LISTING = 'information/list_day_price'


def _source(baseline: Path, src: str, key: str, day: int | None = None) -> Path:
    path = baseline / 'data' / DB.DBPath.PathExact(src, key, day).relative_to(PATH.data)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f'Linked adjustment input: {path}')
    return path


def review_scope(policy: dict, book: AdjfactorBook, baseline: Path, dates: list[int]) -> dict:
    """Freeze a dated restatement. Never promote a pending case or backdate the review."""
    from src.res.risk.cne5 import TuShareCNE5_Calculator
    from src.shared.numeric.return_version import RETURN_VERSION

    through, asof = policy['through'], policy.get('review_asof')
    today = int(datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d'))
    if (policy.get('adjfactor_mode') != 'reviewed' or policy.get('supplement_sha256') != book.digest
            or type(asof) is not int or not through <= asof <= today or dates[-1] != through
            or policy.get('numeric_review') != 'before_acceptance'):
        raise ValueError('Invalid reviewed adjustment snapshot, review date or comparison policy')
    delta = {}
    for day in book.dates(asof=asof):
        if day > through:
            continue
        selected = book.select(day, asof=asof)
        if any(entry.recovery > through for entry in selected.values()):
            raise ValueError(f'Adjustment control outside the frozen sample: {day}')
        delta[str(day)] = sorted(selected)
    if not delta or not set(map(int, delta)).issubset(dates) or min(map(int, delta)) < TuShareCNE5_Calculator.START_DATE:
        raise ValueError('No reviewed changes or missing frozen adjustment history')
    # Only existing Alpha158 partitions are consumed as cached inputs by the panel builders.
    # Missing dates use their ordinary direct calculation. The halt chain has no fixed horizon.
    targets = _targets(baseline, dates, set(map(int, delta)))
    plan = sha256(json.dumps([through, asof, book.digest, delta, targets], sort_keys=True).encode()).hexdigest()
    return dict(return_version=RETURN_VERSION, adjfactor_mode='reviewed', supplement=book.digest,
                review_asof=asof, visible_days=len(delta), delta=delta, targets=targets, plan=plan)


def _targets(baseline: Path, dates: list[int], changed: set[int]) -> dict[str, list[int]]:
    first = dates.index(min(changed))
    targets = {'trade/day': sorted(changed), 'trade/adjprice': dates[first:], _LISTING: []}
    positions = [i for i, day in enumerate(dates) if day in changed]
    for n in MultiKlineUpdater.DAYS:
        # A missing first factor used to borrow the preceding stock's last
        # factor. Existing bars therefore need the grouped fill over all history.
        key = f'{n}day'
        stored = {d for d in dates if d >= MultiKlineUpdater.START_DATE and _source(baseline, 'trade', key, d).is_file()}
        targets[f'trade/{key}'] = sorted(stored | {d for i in positions for d in dates[i:i + n]})
    windows = sorted({d for i in positions for d in dates[i:i + 61]})
    targets['exposure/alpha158'] = [d for d in windows if _source(baseline, 'exposure', 'alpha158', d).is_file()]
    path = _source(baseline, 'index_daily_custom', 'microcap_400')
    if path.exists():
        days = Load.df(path, key_column=None, missing_ok=False)['trade_date']
        if days.empty or not days.is_unique or not set(days).issubset(dates):
            raise ValueError('Invalid frozen microcap index dates')
        targets[_INDEX] = sorted(map(int, days))
    return targets


def _original(baseline: Path, day: int) -> pd.DataFrame:
    return read_quotes(day, path=_source(baseline, 'trade', 'day', day))


def reviewed_quotes(book: AdjfactorBook, baseline: Path, scope: dict, day: int) -> pd.DataFrame:
    """Check controls against immutable originals even after a partial shadow publication."""
    read = partial(_original, baseline)
    result = book.read(day, asof=scope['review_asof'], reader=read)
    if result.issues or sorted(result.applied) != scope['delta'][str(day)]:
        raise ValueError(f'Unresolved frozen quote changes at {day}: {result.issues}')
    raw = read(day).reset_index(drop=True)
    raw['adjfactor'] = result.quotes['adjfactor']
    return raw


def outputs(scope: dict) -> Iterator[tuple[str, str, int | None]]:
    for name, days in scope['targets'].items():
        src, key = name.split('/')
        if name in (_INDEX, _LISTING):
            yield src, key, None
        else:
            for day in days:
                yield src, key, day


def _consume(baseline: Path, scope: dict, ledger: Repair, through: int, changed: dict[int, tuple[int, ...]]) -> bool:
    from src.data.loader.financial_versions import active_financial_versions
    from src.ops.financial_version_replay import _IsolatedCheckpoint

    if not isinstance(ledger.guard, _IsolatedCheckpoint) or active_financial_versions() is None:
        raise RuntimeError('Quote shadows require the isolated financial replay')
    book = AdjfactorBook()
    targets = scope['targets']
    if (book.digest != scope['supplement'] or targets['trade/adjprice'][-1] != through
            or {str(day): list(ids) for day, ids in changed.items()} != scope['delta']):
        raise ValueError('Adjustment receipts differ from frozen evidence')
    done = ledger.receipts('rebuilt')

    def pending(name: str, day: int | None = None) -> bool:
        item = name if day is None else f'{name}/{day}'
        if item in done:
            return False
        ledger.guard(item=item)
        return True

    def save(name: str, frame: pd.DataFrame, day: int | None = None) -> None:
        src, key = name.split('/')
        _publish(ledger, frame, src, key, day)
        ledger.mark('rebuilt', name if day is None else f'{name}/{day}')

    for day in targets['trade/day']:
        if pending('trade/day', day):
            save('trade/day', reviewed_quotes(book, baseline, scope, day), day)
    DATAVENDOR.clear_all()
    if pending(_LISTING):
        save(_LISTING, build_listing_prices(refresh_dates=sorted(changed)))
    for day in targets['trade/adjprice']:
        if pending('trade/adjprice', day):
            save('trade/adjprice', calc_adjprice(day), day)
    DATAVENDOR.clear_all()
    for n in MultiKlineUpdater.DAYS:
        name = f'trade/{n}day'
        for day in targets[name]:
            if pending(name, day):
                save(name, nday_kline(day, n), day)
    alpha = 'exposure/alpha158'
    remaining = [d for d in targets[alpha] if f'{alpha}/{d}' not in done]
    for day, frame in Alpha158Updater.calculate_replay(remaining):
        ledger.guard(item=f'{alpha}/{day}')
        save(alpha, frame, day)
    if _INDEX in targets and pending(_INDEX):
        index = MicroCap_400()
        returns = []
        for day in targets[_INDEX]:
            value = ledger.read('microcap', str(day))
            if value is None:
                ledger.guard(item=f'{_INDEX}/{day}')
                pct = float(index.index_return(day)) * 100
                if not isfinite(pct):
                    raise ValueError(f'Invalid microcap return at {day}')
                value = {'pct_chg': pct}
                ledger.mark('microcap', str(day), value)
                DATAVENDOR.data_storage_control()
            returns.append(value['pct_chg'])
        save(_INDEX, pd.DataFrame({'trade_date': np.array(targets[_INDEX], dtype=int), 'pct_chg': returns}))
    expected = {f'{src}/{key}' + (f'/{day}' if day is not None else '') for src, key, day in outputs(scope)}
    if ledger.receipts('rebuilt') != dict.fromkeys(expected, True):
        raise ValueError('Missing adjustment publications')
    return True


def make_step(baseline: Path, scope: dict) -> AdjfactorStep:
    return AdjfactorStep(scope['supplement'], scope['plan'], partial(_consume, baseline, scope),
                         scope['review_asof'], partial(_original, baseline))
