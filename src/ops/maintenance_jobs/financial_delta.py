"""Plan revision-to-revision comparisons of reviewed financial factor partitions."""
from __future__ import annotations

from copy import copy
from hashlib import sha256
import json
from typing import NamedTuple

from src.data.loader import DATAVENDOR, INDI
from src.ops.maintenance_stages import StageReports
from src.ops.nightly_factor_repair import Repair
from src.proj import CALENDAR
from src.res.factor.calculator import FactorCalculator
from .financial_indicators import _INPUTS

__all__ = ['priority_plan', 'record_corrections', 'pending_rechecks', 'EARNINGS_FACTORS', 'HISTORY_CONTRACT',
           'followup_windows']

# Keep this independent of the PIT audit CSV. A logged conflict is not a correction.
_LATEST = {
    'assets_to_eqt': 'ta_equ', 'ca_to_assets': 'assetcur_asset', 'cash_ratio': 'ratio_cash',
    'current_ratio': 'ratio_current', 'debt_to_assets': 'liab_ta', 'debt_to_eqt': 'liab_equ',
    'quick_ratio': 'ratio_quick',
}
_EXPENSE = ('expense_sales_qtr', 'expense_sales_ttm', 'expense_sales_zscore', 'npro_core_ratio')
_DIRECT = {
    **{f'indicator/{field}': (name,) for field, name in _LATEST.items()},
    **{f'indicator/{field}': _INPUTS[field] for field in ('eps', 'gross_margin', 'profit_dedt', 'roic', 'tangible_asset')},
    'indicator/extra_item': _INPUTS['profit_dedt'],  # Evidence for the non-recurring profit adjustment.
    'indicator/ocfps': (),  # CNE5 earnings_yield is recomputed in the dependent exposure stage.
    **{f'income/{field}': _EXPENSE for field in ('admin_exp', 'sell_exp', 'fin_exp')},
    **{f'income/{field}': ('npro_core_ratio',) for field in ('biz_tax_surchg', 'rd_exp', 'core_rd_exp')},
    'balance/cip': ('lpnp',),
    'cashflow/stot_inflows_inv_act': ('cfo_cf_qtr',),
    'income/ebit': ('ebit_tangible_ttm', 'ebitev_ttm', 'ebitev_ttm_rank1y', 'ebitev_ttm_rank3y'),
    'income/ebitda': ('ebitdaev_ttm', 'ebitdaev_ttm_rank1y', 'ebitdaev_ttm_rank3y'),
}
# Change this for a formula or dependency change, not for a filing edit.
_CONTRACT = 'priority_inputs_v1'
HISTORY_CONTRACT = 'pit_cumulative_basis_v4'
EARNINGS_FACTORS = frozenset(_DIRECT['income/ebit'] + _DIRECT['income/ebitda'])


class _Window(NamedTuple):
    key: str
    name: str
    start: int
    stop: int
    codes: tuple[int, ...]


def _quarter_limit(period: int, count: int) -> int:
    ends = (331, 630, 930, 1231)
    quarter = period // 10000 * 4 + ends.index(period % 10000) + count
    return quarter // 4 * 10000 + ends[quarter % 4]


def _selection_windows(changes, supplements, values) -> list[_Window]:
    """Bound each changed disclosure by its PIT interval, query depth and any historical rank panel."""
    result = []
    for item, intervals in changes.items():
        table, field, stock, period, _ = item.split('/')
        # Invested capital has no direct consumers. The selector checks each
        # dependent ROIC separately, including subsequent opening corrections.
        if (table, field) == ('indicator', 'invest_capital'):
            continue
        transition = supplements.issuer_transition(int(stock), int(period))
        codes = transition[:2] if transition else (int(stock),)
        for name in _DIRECT[f'{table}/{field}']:
            if name not in values:
                continue
            # Latest reads three outputs. Quarterly and cumulative TTM
            # queries add 4 lag + 4 padding quarters, EBITDA is semiannual.
            # ROIC z-score takes 12 outputs, and rolling TTM adds 8 more.
            depth = {'roic_qtr': 11, 'roic_ttm': 19, 'roic_zscore': 20}.get(name, 14 if field == 'ebitda' else 11)
            for start, stop in intervals:
                end = min(stop, _quarter_limit(int(period), depth))
                if start >= end:
                    continue
                if name.endswith(('_rank1y', '_rank3y')):
                    years = 1 if name.endswith('_rank1y') else 3
                    end = next((day for day in sorted(values[name])
                                if day >= end and CALENDAR.td_start_end(day, years, 'y')[0] >= end), 99991231)
                result.append(_Window(f'{item}/selection/{start}', name, start, end, codes))
    return result


def followup_windows(starts: dict[str, int], values: dict[str, list[int]]) -> dict[str, list[tuple[int, int]]]:
    """Reuse existing query depths and trailing rank windows for the incremental review."""
    changes = {}
    for key, day in starts.items():
        _, field, _, period, _ = key.split('/')
        if field in ('bps', 'diluted2_eps'):
            continue
        # Both EV and its ranks use semiannual EBITDA, with no interpolation.
        if field == 'ebitda' and int(period) % 10000 not in (630, 1231):
            continue
        changes[key] = [(day, 99991231)]
    # BPS and diluted EPS enter leverage and growth in the subsequent full CNE5 stage.
    if INDI.supplements is None:
        raise RuntimeError('Missing financial replay supplements')
    result: dict[str, list[tuple[int, int]]] = {}
    for window in _selection_windows(changes, INDI.supplements, values):
        # The exact TTM denominator reads eight additional quarters and four for alignment.
        stop = (_quarter_limit(int(window.key.split('/')[3]), 15)
                if window.key.startswith('indicator/tangible_asset/') else window.stop)
        result.setdefault(window.name, []).append((window.start, stop))
    return result


def _windows(before, after, supplements, values) -> list[_Window] | None:
    """Use both sides of a removal or date change. Unknown dependencies require full comparison."""
    changes = []
    for key in sorted(before.keys() | after.keys()):
        if before.get(key) == after.get(key):
            continue
        parts = key.split('/')
        family = '/'.join(parts[:2])
        if len(parts) < 5 or family not in _DIRECT:
            return None
        code, period, start = map(int, parts[2:5])
        transition = supplements.issuer_transition(code, period)
        codes = transition[:2] if transition else (code,)
        # Only another correction present on both sides can close the old
        # interval. An exclusion is not an affirmative replacement.
        prefix = '/'.join(parts[:4]) + '/'
        stop = min((int(k.split('/')[4]) for k in before.keys() & after.keys()
                    if k.startswith(prefix) and k.count('/') == 4 and int(k.split('/')[4]) > start),
                   default=99991231)
        for name in _DIRECT[family]:
            end = stop
            if name in _LATEST.values():
                # acc_latest requests 3 observations plus 4 padding quarters.
                end = min(end, _quarter_limit(period, 7))
            elif name == 'npro_core_ratio':
                # get_fin_hist(...@ttm, 1) reads at most nine quarters.
                end = min(end, _quarter_limit(period, 9))
            elif name.endswith(('_rank1y', '_rank3y')) and stop != 99991231:
                # Use the same 252/756-session interval as the valuation panel.
                # A calendar anniversary can still include pre-restatement days.
                years = 1 if name.endswith('_rank1y') else 3
                end = next((day for day in sorted(values.get(name, ()))
                            if day >= stop and CALENDAR.td_start_end(day, years, 'y')[0] >= stop), 99991231)
            elif not name.endswith(('_rank1y', '_rank3y')):
                # Some historical transforms query past as-of dates. Without
                # a proven lookback keep the rest of the frozen inventory.
                end = 99991231
            changes.append(_Window(key, name, start, end, codes))
    return changes


def _v2_inputs(inputs):
    # Reverse the reviewed December 22 and 23 additions. Require the canonical
    # snapshot of its parent, including all vendor exclusions and issuer aliases.
    additions = ('cashflow/stot_inflows_inv_act/600086/', 'income/sell_exp/600086/',
                 'indicator/quick_ratio/920030/20231231/', 'indicator/profit_dedt/920405/',
                 'indicator/profit_dedt/920519/', 'indicator/profit_dedt/920809/20220930/',
                 'indicator/eps/920152/', 'indicator/gross_margin/874519/', 'indicator/profit_dedt/920152/',
                 'indicator/profit_dedt/920249/', 'indicator/profit_dedt/920489/')
    baseline = {key: value for key, value in inputs.items()
                if not key.startswith(additions) and '/920469/' not in key}
    checksum = sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest()
    if checksum == 'f4317ced2388cf60941b788ab16253c1a0507ce64e20ce07da6cbbead7eaf6f1':
        return baseline
    return None


def _legacy_receipts(ledger: Repair, guard) -> set[str]:
    """One-time v2 -> v3/v4 bridge. Require matching job, parents, scope and both old revisions."""
    reports = getattr(guard, 'stage_reports', None)
    if not isinstance(reports, StageReports) or reports.scope is not None:
        return set()
    stages = reports.job.stages or {}
    pair = ('pit_review', 'income_review')
    if tuple(stages[name]['revision'] for name in pair) not in (('v3', 'v3'), ('v4', 'v4')):
        return set()
    identity = reports.job.identity
    epochs = reports.epochs.get(identity, {})
    previous = copy(reports)
    previous.job = reports.job._replace(stages={**stages, **{
        name: {**stages[name], 'revision': 'v2'} for name in pair}})
    # Both revisions were released together. Never adopt another task's
    # receipts just because its factor names or date count happen to match.
    generations = range(epochs.get('income_review', 0) - 1, epochs.get('job', 0), -1)
    for generation in (*generations, None):
        # v2 may have been present at initialization, with no stage epochs.
        previous_epochs = {key: value for key, value in epochs.items() if key not in pair}
        if generation is not None:
            previous_epochs.update(dict.fromkeys(pair, generation))
        previous.epochs = {identity: previous_epochs}
        revision = previous.namespace('income_review', '')
        old = Repair(ledger.db, guard, ledger.reserve, revision=revision, scoped=True)
        if old.read('complete', 'income_review'):
            return set(old.receipts('values'))
    return set()


def _incomplete_dates(guard, candidates: set[str], values) -> set[str]:
    """Older workers checked exits but could silently omit first-day listings."""
    incomplete = set()
    pool = set()
    active = None
    for day, name in sorted((day, name) for name, days in values.items() for day in days
                            if f'{name}/{day}' in candidates):
        item = f'{name}/{day}'
        guard(stage='income_review', item=f'universe/{item}')
        if day != active:
            active = day
            expected = DATAVENDOR.secid(day)
            pool = set(expected)
            if len(pool) != len(expected):
                pool.clear()
        frame = FactorCalculator.get(name).load_factor(day)
        if not pool or len(frame) != len(pool) or set(frame.secid) != pool:
            incomplete.add(item)
    return incomplete


def pending_rechecks(ledger: Repair, plan: dict) -> set[str]:
    """Do not erase historical values receipts, even when they need stricter verification."""
    return set(plan['recheck']).difference(ledger.receipts('universe_verified'))


def priority_plan(ledger: Repair, anchor: Repair, guard, values, *, contract: str = _CONTRACT,
                  selection: dict | None = None) -> dict:
    """Freeze reuse and targeting once. Incomplete or unverified dates always get a full pass."""
    supplements = INDI.supplements
    if supplements is None:
        raise RuntimeError('Financial replay requires the reviewed filings')
    inputs = supplements.replay_inputs()
    plan = ledger.read('scope', 'priority')
    if plan is not None:
        if plan['inputs'] != inputs or plan['contract'] != contract:
            raise RuntimeError('Financial inputs changed within a frozen income_review. Advance its stage revision.')
        return plan
    latest = anchor.read('priority', 'latest')
    verified = set()
    changes: dict[str, dict] = {}
    windows = None
    if latest and latest['revision'] != ledger.revision:
        prior = Repair(ledger.db, guard, ledger.reserve, revision=latest['revision'], scoped=True)
        snapshot = prior.read('scope', 'priority')
        policy_upgrade = (contract == HISTORY_CONTRACT and snapshot is not None
                          and snapshot['contract'] in ('pit_cumulative_basis_v2', 'pit_cumulative_basis_v3'))
        if snapshot and (snapshot['contract'] == contract or policy_upgrade):
            windows = _windows(snapshot['inputs'], inputs, supplements, values)
            verified = set(prior.receipts('values')).union(snapshot['reused']) - pending_rechecks(prior, snapshot)
            if policy_upgrade and selection is None:
                affected = EARNINGS_FACTORS.union(_INPUTS['roic'])
                verified = {item for item in verified if item.split('/')[0] not in affected}
            elif policy_upgrade and selection is not None:
                if selection['contract'] != snapshot['contract']:
                    raise RuntimeError('Financial PIT audit does not match prior replay contract')
                if windows is not None:
                    # Prior v2 priority scope excluded early earnings dates.
                    # They may already have a full verified broad comparison.
                    if snapshot['contract'] == 'pit_cumulative_basis_v2':
                        verified.update(item for item in anchor.receipts('values')
                                        if item.split('/')[0] in EARNINGS_FACTORS
                                        and int(item.split('/')[1]) < 20180930)
            # An evidence migration may have reopened only the missing dates.
            recorded = prior.receipts('corrections')
            for key, affected in snapshot['changes'].items():
                if key not in recorded and snapshot['inputs'].get(key) == inputs.get(key):
                    changes[key] = {name: interval for name, interval in affected.items() if name in values}
    elif not latest:
        before = _v2_inputs(inputs)
        if before is not None:
            if contract == _CONTRACT:
                verified = _legacy_receipts(ledger, guard)
            windows = _windows(before, inputs, supplements, values)
    focus = _selection_windows(selection['changes'], supplements, values) if selection else []
    if windows is not None:
        windows.extend(focus)
    # A corrected listing history can change the universe without a filing
    # edit. Check every inherited partition when freezing a new revision.
    current = set(ledger.receipts('values'))
    incomplete = _incomplete_dates(guard, verified | current, values)
    verified -= incomplete
    recheck = current & incomplete
    reused, targets = [], {}
    for window in windows if windows is not None else focus:
        if window.name in values:
            changes.setdefault(window.key, {})[window.name] = [window.start, window.stop]
    if windows is not None:
        for name, days in values.items():
            relevant = [w for w in windows if w.name == name]
            for day in days:
                item = f'{name}/{day}'
                if item not in verified:
                    continue
                affected = {code for w in relevant if w.start <= day < w.stop for code in w.codes}
                if not affected:
                    reused.append(item)
                elif not name.endswith(('_rank_delta', '_augment')):
                    targets[item] = sorted(affected)
    plan = dict(inputs=inputs, contract=contract, reused=reused, targets=targets, changes=changes,
                recheck=sorted(recheck))
    if focus:
        plan['focus'] = sorted({f'{w.name}/{day}' for w in focus for day in values[w.name]
                                if w.start <= day < w.stop})
    # Repair.mark commits individually. Publish this pair in one transaction
    # so a pause cannot advance the baseline without its correction windows.
    with ledger.db:
        ledger.db.executemany('INSERT OR REPLACE INTO checkpoints VALUES (?,?,?)', [
            (ledger.prefix + 'scope', 'priority', json.dumps(plan)),
            (anchor.prefix + 'priority', 'latest', json.dumps({'revision': ledger.revision})),
        ])
    return plan


def record_corrections(ledger: Repair, plan: dict, values: dict[str, list[int]]) -> None:
    """Record only nonempty intersections backed by actual comparison receipts."""
    verified = set(ledger.receipts('values')).union(plan['reused']) - pending_rechecks(ledger, plan)
    recorded = ledger.receipts('corrections')
    for key, windows in plan['changes'].items():
        if key in recorded:
            continue
        dates = {name: [day for day in values[name] if start <= day < stop]
                 for name, (start, stop) in windows.items()}
        dates = {name: days for name, days in dates.items() if days}
        if dates and all(f'{name}/{day}' in verified for name, days in dates.items() for day in days):
            ledger.mark('corrections', key, {'value': plan['inputs'].get(key), 'dates': dates})
