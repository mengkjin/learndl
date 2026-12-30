"""Shared NumPy selection, evolution and accounting for portfolio generators.

Pandas is confined to input/output adapters. Historical top/Yale semantics,
including missing quote rows and rounding, are preserved. Positions and input
caches belong to each run. The original builder supplies the reference backend.
"""
from __future__ import annotations

__all__ = [
    'GeneratorBackend',
    'BLOCK_DAYS',
    'UnsupportedGenerator',
    'Position',
    'Quotes',
    'Selection',
    'descending_order',
    'prepare_selection',
    'select',
    'matching',
    'weighted_return',
    'evolve',
    'turnover',
    'account_step',
    'from_port',
    'Inputs',
    'validate_group',
    'generate_arrays',
    'account_arrays',
    'publish',
    'run_generator',
]

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.data import DATAVENDOR
from src.proj import CALENDAR, Const
from src.res.portfolio import AccountConfig, Portfolio, Port, PortfolioAccount
from src.res.portfolio.port_creator import PortCreateResult
from src.res.portfolio.construction.market_inputs import CURRENT, MarketInputs
from .builder import PortfolioGroupBuilder
from .generator.basic import BasicPortfolioCreator

GeneratorBackend = Literal['legacy', 'array', 'auto']
BLOCK_DAYS = 128


class UnsupportedGenerator(ValueError):
    """A known unsupported contract; only this exception permits auto fallback."""


@dataclass(frozen=True)
class Position:
    ids: np.ndarray
    weights: np.ndarray
    date: int
    value: float = 1.
    exists: bool = True

    @classmethod
    def empty(cls, date):
        return cls(np.empty(0, dtype=np.int64), np.empty(0), int(date), exists=False)


@dataclass(frozen=True)
class Quotes:
    ids: np.ndarray  # unique, ascending
    returns: np.ndarray


@dataclass(frozen=True)
class Selection:
    ids: np.ndarray
    alpha: np.ndarray
    industry: np.ndarray
    rankpct: np.ndarray
    industry_rank: np.ndarray
    descending: np.ndarray


def descending_order(values):
    """pandas nargsort's default descending quicksort, including tie ordering."""
    valid = np.flatnonzero(~np.isnan(values))
    reverse = valid[::-1]
    order = reverse[np.argsort(values[reverse], kind='quicksort')][::-1]
    return np.concatenate((order, np.flatnonzero(np.isnan(values))))


def prepare_selection(ids, alpha, industry):
    n = len(ids)
    rankpct = np.full(n, np.nan)
    valid = np.flatnonzero(~np.isnan(alpha))
    ascending = valid[np.argsort(alpha[valid], kind='stable')]
    rankpct[ascending] = np.arange(1, len(valid) + 1) / max(1, len(valid))
    ranks = np.full(n, np.nan)
    # rank(method='first') breaks ties by original candidate row order.
    for code in np.unique(industry):
        members = np.flatnonzero((industry == code) & ~np.isnan(alpha))
        order = members[np.argsort(-alpha[members], kind='stable')]
        ranks[order] = np.arange(1, len(order) + 1)
    return Selection(ids, alpha, industry, rankpct, ranks, descending_order(alpha))


def select(day: Selection, old: Position, conf, date: int) -> Position:
    held = np.isin(day.ids, old.ids[old.weights > 0])
    cumulative = np.empty(len(held), dtype=np.int64)
    cumulative[day.descending] = np.cumsum(held[day.descending])
    buffered = ((day.rankpct >= conf.buffer_zone)
                | ((cumulative <= conf.stay_num) & (day.rankpct >= conf.no_zone)))
    stay = held & buffered
    counts = np.bincount(day.industry[stay], minlength=int(day.industry.max()) + 1 if len(day.ids) else 0)
    eligible = (~stay) & (day.industry_rank < conf.indus_slots - counts[day.industry])
    # The reference sorts the already descending, filtered frame AGAIN. This
    # matters for ties; reusing the first ordering changes the chosen stocks.
    remaining = day.descending[eligible[day.descending]]
    entry = remaining[descending_order(day.alpha[remaining])]
    count = conf.n_best - int(stay.sum())
    entry = entry[:count]  # also mirrors DataFrame.head for negative counts
    chosen = np.union1d(day.ids[stay], day.ids[entry])
    return Position(chosen, np.full(len(chosen), 1. / len(chosen)) if len(chosen) else np.empty(0),
                    int(date), old.value)


def matching(position: Position, quotes: Quotes):
    index = np.searchsorted(quotes.ids, position.ids)
    valid = index < len(quotes.ids)
    valid[valid] &= quotes.ids[index[valid]] == position.ids[valid]
    return valid, index[valid]


def weighted_return(position: Position, quotes: Quotes):
    valid, index = matching(position, quotes)
    return (position.weights[valid] * quotes.returns[index]).sum()


def evolve(position: Position, date: int, quotes: Quotes | None) -> Position:
    if quotes is None:
        return Position(position.ids, position.weights, int(date), position.value, position.exists)
    valid, index = matching(position, quotes)
    weights = position.weights
    new = weights.astype(float, copy=True)
    new[valid] *= 1. + quotes.returns[index]
    value = position.value * (1. + new.sum() - weights.sum())
    if not np.isfinite(value) or value == 0:
        raise UnsupportedGenerator('nonfinite or zero portfolio value during evolution')
    weights = new * position.value / value
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise UnsupportedGenerator('evolution left the finite long-only domain')
    order = descending_order(weights)
    return Position(position.ids[order], weights[order], int(date), value, position.exists)


def turnover(new: Position, old: Position, decimals: int):
    if not new.exists or new is old:
        return 0.
    if not len(new.ids):
        return np.round(np.abs(old.weights).sum(), decimals)
    if not len(old.ids):
        return np.round(np.abs(new.weights).sum(), decimals)
    ids = np.union1d(new.ids, old.ids)
    weights = np.zeros(len(ids))
    weights[np.searchsorted(ids, new.ids)] += new.weights
    # Port.__sub__ uses ``another * -1``; __mul__ calls rescale, so the
    # reference normalizes the OLD position before subtracting it.
    with np.errstate(divide='ignore', invalid='ignore'):
        previous = old.weights / old.weights.sum()
    weights[np.searchsorted(ids, old.ids)] -= np.nan_to_num(previous, nan=0.)
    return np.round(np.abs(weights).sum(), decimals)


def account_step(old, new, bench, close, bench_close, old_open, new_open, old_vwap, new_vwap,
                 ret_decimals, turn_decimals):
    pf_close = weighted_return(new, close)
    bm = weighted_return(bench, bench_close)
    overnight_open = (weighted_return(old, old_open) + 1.) - 1.
    shadow_open = (weighted_return(new, new_open) + 1.) - 1.
    overnight_vwap = (weighted_return(old, old_vwap) + 1.) - 1.
    shadow_vwap = (weighted_return(new, new_vwap) + 1.) - 1.
    pf_open = (pf_close + 1.) * (overnight_open + 1.) / (shadow_open + 1.) - 1.
    pf_vwap = (pf_close + 1.) * (overnight_vwap + 1.) / (shadow_vwap + 1.) - 1.
    return np.array([np.round(pf_open, ret_decimals), np.round(bm, ret_decimals),
                     turnover(new, old, turn_decimals), np.round(overnight_open, ret_decimals),
                     np.round(pf_close, ret_decimals), np.round(pf_open, ret_decimals),
                     np.round(pf_vwap, ret_decimals)])


def from_port(port):
    ids, weights = port.secid.copy(), port.weight.copy()
    if len(np.unique(ids)) != len(ids) or np.any(weights < 0) or not np.isfinite(weights).all():
        raise UnsupportedGenerator('positions must have unique IDs and finite long-only weights')
    if not np.isfinite(port.value) or port.value <= 0:
        raise UnsupportedGenerator('positions must have positive finite value')
    return Position(ids, weights, int(port.date), float(port.value), bool(port))


class Inputs:
    """Bounded, block-local adapters; quote requests shared across submodels."""
    def __init__(self, prepared: MarketInputs | None = None):
        self.prepared = prepared
        self.quotes = {}
        self.industries = {}
        self.benchmarks = {}

    def clear(self):
        self.quotes.clear()
        self.industries.clear()
        self.benchmarks.clear()

    def quote(self, date0, date1=None, price: Literal['close', 'open', 'vwap'] = 'close'):
        date0 = int(DATAVENDOR.td(date0))
        date1 = int(DATAVENDOR.td(date0, 1)) if date1 is None else int(date1)
        key = (date0, date1, price)
        if key not in self.quotes:
            prepared = self.prepared.quote(date0, date1, price) if self.prepared else None
            if prepared is not None:
                ids, raw = prepared
                values = np.where(np.isnan(raw), 0., raw)
                if not np.isfinite(values).all():
                    raise UnsupportedGenerator('nonfinite prepared quote returns')
                self.quotes[key] = Quotes(ids, values)
                return self.quotes[key]
            q = DATAVENDOR.get_quote_ret(date0, date1, 'close', price, portfolio=True)
            if q is None:
                raise ValueError(f'Ret Quote (at {date1}) does not exist')
            ids = q['secid'].to_numpy(dtype=np.int64) if 'secid' in q else q.index.to_numpy(dtype=np.int64)
            if len(np.unique(ids)) != len(ids):
                raise UnsupportedGenerator('duplicate security IDs in returns')
            values = q['ret'].fillna(0).to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise UnsupportedGenerator('nonfinite quote returns')
            order = np.argsort(ids)
            self.quotes[key] = Quotes(ids[order], values[order])
        return self.quotes[key]

    def held_quote(self, position, end=None, price: Literal['close', 'open', 'vwap'] = 'close'):
        """Check missing held endpoints once per block, including for prepared inputs."""
        start = int(DATAVENDOR.td(position.date))
        end = int(DATAVENDOR.td(start, 1)) if end is None else int(end)
        quotes = self.quote(start, end, price)
        valid, _ = matching(position, quotes)
        if valid.all():
            return quotes
        missing = position.ids[~valid]
        repaired = DATAVENDOR.get_quote_ret(start, end, 'close', price, secid=missing)
        ids = np.concatenate((quotes.ids, missing))
        values = np.concatenate((quotes.returns, repaired.ret.reindex(missing).fillna(0).to_numpy(dtype=float)))
        order = np.argsort(ids)
        self.quotes[start, end, price] = Quotes(ids[order], values[order])
        return self.quotes[start, end, price]

    def drift(self, state, date):
        old, new = int(DATAVENDOR.td(state.date)), int(DATAVENDOR.td(date))
        q = None if old == new else self.held_quote(state, new)
        return evolve(state, date, q)

    def benchmark(self, portfolio, date):
        key = (id(portfolio), int(date))
        if key not in self.benchmarks:
            # T50 receives a plain Portfolio produced by Universe, not a lazy
            # Benchmark that might load/write projected weights.
            use_date = portfolio.closest_avail_date(date)
            port = portfolio.ports.get(use_date)
            state = Position.empty(date) if port is None else self.drift(from_port(port), date)
            self.benchmarks[key] = state
        return self.benchmarks[key]

    def selection(self, builder, date):
        model = builder.alpha.get(date)
        if len(np.unique(model.secid)) != len(model.secid):
            raise UnsupportedGenerator('duplicate alpha security IDs')
        benchmark = builder.benchmark.get(date, closest=True)
        candidates = builder.creator.conf.get_candidate_pool(date, model, benchmark)
        if not len(candidates):
            return prepare_selection(candidates, np.empty(0), np.empty(0, dtype=int))
        # Preserve the self-composite normalization, including constant/NaN alpha.
        sorted_model = builder.creator.conf.get_sorting_alpha(date, model).align(candidates)
        alpha = sorted_model.alpha
        if np.isinf(alpha).any():
            raise UnsupportedGenerator('infinite normalized alpha')
        # A missing prediction date uses the closest older Amodel; its
        # to_dataframe(indus=True) uses that model's date in the legacy path.
        industry_date = sorted_model.date
        if industry_date not in self.industries:
            industry = self.prepared.industry(industry_date) if self.prepared else None
            self.industries[industry_date] = (industry if industry is not None
                                              else DATAVENDOR.INFO.get_indus(industry_date))
        labels = self.industries[industry_date].reindex(candidates)['indus'].fillna('unknown')
        industry = pd.factorize(labels, sort=False)[0]
        result = prepare_selection(candidates, alpha, industry)
        return result


def validate_group(group):
    if group.category not in ('top', 'screen', 'revscreen', 'reinforce') or group.lags != [0]:
        raise UnsupportedGenerator('only unlagged top, screen, revscreen and reinforce generation is supported')
    if group.acc_kwargs != dict(analytic=False, attribution=False, trade_engine='yale', daily=False):
        raise UnsupportedGenerator('requires yale accounting without daily mode or risk attribution')
    for builder in group.builders:
        conf = builder.creator.conf
        if type(builder.benchmark) is not Portfolio or builder.benchmark.is_default:
            raise UnsupportedGenerator('requires an explicit, preloaded universe Portfolio')
        values = [conf.n_best, conf.turn_control, conf.buffer_zone, conf.no_zone, conf.indus_control]
        if (not np.isfinite(values).all() or conf.n_best <= 0 or not isinstance(conf.n_best, (int, np.integer))
                or not all(0 <= v <= 1 for v in values[1:])):
            raise UnsupportedGenerator('invalid long-only top selection parameters')


def generate_arrays(group, inputs, block_days):
    records = [{int(d): from_port(p) for d, p in b.portfolio.ports.items()} for b in group.builders]
    states = [r[max(r)] if r else None for r in records]
    for start in range(0, len(group.relevant_dates), block_days):
        inputs.clear()
        for date in group.relevant_dates[start:start + block_days]:
            for i, builder in enumerate(group.builders):
                if not builder.alpha.has(date):
                    continue
                old = states[i]
                old = Position.empty(date) if old is None else inputs.drift(old, date)
                day = inputs.selection(builder, date)
                state = select(day, old, builder.creator.conf, date)
                records[i][int(date)] = states[i] = state
    return records


def account_arrays(group, records, inputs, block_days):
    plans = []
    for builder, positions in zip(group.builders, records, strict=True):
        config = AccountConfig(builder.portfolio.name, builder.benchmark_name, group.start, group.end,
                               False, False, 'yale', False)
        resumed = (PortfolioAccount.load(builder.resume_path_account) if Const.Model.resume_fmp_account
                   else PortfolioAccount())
        if Const.Model.resume_fmp_account:
            resumed.filter_dates(end=int(builder.resumed_portfolio_end_date))
        dates = np.array(sorted(positions), dtype=np.int64)
        if len(dates):
            begin = max(int(dates.min()), group.start, resumed.max_model_date + 1)
            end = min(int(DATAVENDOR.td(int(dates.max()), 5)), group.end,
                      int(DATAVENDOR.td(CALENDAR.updated(), -1)))
            dates = np.intersect1d(DATAVENDOR.td_within(begin, end), dates)
        ends = (np.concatenate((dates[1:], [DATAVENDOR.td(end, 1)])) if len(dates) else dates.copy())
        starts = CALENDAR.offset(dates, 1, 'td') if len(dates) else dates.copy()
        old = None
        if len(dates):
            previous = resumed.max_model_date
            old = (inputs.drift(positions[previous], int(dates[0]))
                   if previous in positions else Position.empty(dates[0]))
        plans.append(dict(builder=builder, positions=positions, config=config, resumed=resumed,
                          dates=dates, ends=ends, starts=starts, old=old,
                          rows=np.zeros((len(dates), 7)), indices={int(d): i for i, d in enumerate(dates)}))
    all_dates = np.unique(np.concatenate([p['dates'] for p in plans])) if plans else np.empty(0, dtype=int)
    for start in range(0, len(all_dates), block_days):
        inputs.clear()
        for date in all_dates[start:start + block_days]:
            for plan in plans:
                i = plan['indices'].get(int(date))
                if i is None:
                    continue
                old, new = plan['old'], plan['positions'][int(date)]
                end = int(plan['ends'][i])
                bench = inputs.benchmark(plan['builder'].benchmark, date)
                close = inputs.held_quote(new, end)
                row = account_step(old, new, bench, close, inputs.held_quote(bench, end),
                                   inputs.held_quote(old, price='open'), inputs.held_quote(new, price='open'),
                                   inputs.held_quote(old, price='vwap'), inputs.held_quote(new, price='vwap'),
                                   Const.Factor.ROUNDING.ret, Const.Factor.ROUNDING.turnover)
                if not np.isfinite(row).all():
                    raise UnsupportedGenerator('nonfinite account result')
                plan['rows'][i] = row
                plan['old'] = inputs.drift(new, end)
    return plans


def publish(group, records, plans):
    """Only after successful computation, materialize legacy objects and archives."""
    for builder, positions, plan in zip(group.builders, records, plans, strict=True):
        new_dates = set(positions) - set(builder.portfolio.ports)
        for date in sorted(new_dates):
            state = positions[date]
            port = Port(pd.DataFrame({'secid': state.ids, 'weight': state.weights}), date,
                        builder.portfolio.name, state.value)
            builder.portfolio.append(port)
            builder.creations.append(PortCreateResult(port, len(port) == builder.creator.conf.n_best))
            builder.port = port
        builder.portfolio.activate_accountant()
        if len(plan['dates']):
            frame = pd.DataFrame(plan['rows'], columns=['pf', 'bm', 'turn', 'overnight', 'pf_close', 'pf_open', 'pf_vwap'])
            frame['model_date'], frame['start'], frame['end'] = plan['dates'], plan['starts'], plan['ends']
            frame['pf'] -= frame['turn'] * plan['config'].trade_cost
            frame['excess'] = frame['pf'] - frame['bm']
            frame['analytic'], frame['attribution'] = None, None
            fresh = PortfolioAccount(frame[PortfolioAccount.columns_all], plan['config'])
            account = PortfolioAccount.Concat(plan['resumed'], fresh)
        else:
            account = plan['resumed']
        account.with_index(builder.port_index)
        builder.portfolio.accountant.account = account
    group.accounted = True
    group.save_portfolios()
    for builder, plan in zip(group.builders, plans, strict=True):
        builder.account.save(builder.resume_path_account, indent=builder.indent + 1, vb_level=builder.vb_level,
                             resumed=not plan['resumed'].empty)


def run_generator(
    group: PortfolioGroupBuilder,
    backend: GeneratorBackend = 'auto',
    *,
    prepared_root=None,
    block_days: int = BLOCK_DAYS,
) -> pd.DataFrame:
    """Build and account for portfolios using the supported production backend."""
    if backend not in ('legacy', 'array', 'auto'):
        raise ValueError(f'unknown generator backend: {backend}')
    if block_days <= 0:
        raise ValueError('block_days must be positive')
    if backend != 'legacy':
        try:
            group.builders_setup()
            validate_group(group)
            configs = []
            for builder in group.builders:
                creator = builder.creator
                if not isinstance(creator, BasicPortfolioCreator):
                    raise UnsupportedGenerator('requires a basic portfolio creator')
                conf = creator.conf
                configs.append(conf)
                default = type(conf)()
                for key in ('n_best', 'turn_control', 'buffer_zone', 'no_zone',
                            'indus_control', 'screen_ratio', 'sorter', 'screener'):
                    if getattr(conf, key) != getattr(default, key):
                        raise UnsupportedGenerator(f'nondefault {key}: use legacy input and calculation path')
            prepared: MarketInputs | None = CURRENT.get()
            if prepared_root is not None:
                from .prepared_market import PreparedMarket
                try:
                    prepared = PreparedMarket(prepared_root)
                except (OSError, ValueError, KeyError) as exc:
                    raise UnsupportedGenerator(str(exc)) from exc
            group.builders_resume()
            for conf in configs:
                conf.alpha_sorter.get_alpha_models(group.relevant_dates)
                conf.alpha_screener.get_alpha_models(group.relevant_dates)
            inputs = Inputs(prepared)
            records = generate_arrays(group, inputs, block_days)
            plans = account_arrays(group, records, inputs, block_days)
        except UnsupportedGenerator as exc:
            if backend == 'array':
                raise
            group.logger.warning(f'Portfolio array fallback: {exc}')
        else:
            publish(group, records, plans)
            return group.total_account()
    group.build()
    return group.total_account()
