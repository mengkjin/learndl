"""Run the two-pool TOP50 timing and active-weight experiments."""
from __future__ import annotations

__all__ = [
    'run_top50', 'research_gate', 'ARMS', 'AccountMetrics', 'CHUNK', 'COSTS', 'Comparison', 'POOLS',
]

import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

import numpy as np

from src.proj import CALENDAR, PATH, DB

from .data import PanelData, chronological_split
from src.res.services import services
from .portfolio import PortfolioConstraints
from .progress import progress
from .real_data import RealDataConfig, _alpha_source, prepare_real_data
from .top50 import Account, DayMarket, HORIZONS, Ridge, intersection, replay, swap_labels, tape_target, tilt_labels
from .walk_forward import bootstrap_relative, fingerprint, quarter_returns, write_json

POOLS = ('intersection', 'legacy')
ARMS = ('single', 'multi', 'tilt')
COSTS = (6.5, 8.5)
CHUNK = 32


def _digest(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _snapshot(config: dict, name: str, folder: Path, start: int, end: int) -> tuple[PanelData, dict]:
    expected = np.asarray(CALENDAR.range(start, end, 'td', until_today=False), dtype=np.int64)
    if not len(expected):
        raise ValueError(f'No trading sessions in {name}')
    settlements = np.asarray(CALENDAR.offset(expected, 1, 'td'), dtype=np.int64)
    cutoff = {'train': 20230101, 'valid': 20230101, 'development': 20260101, 'holdout': 20270101}[name]
    if settlements[-1] >= cutoff:
        raise ValueError(f'{name} would read a settlement on or after {cutoff}')
    custom = config.get('panels', {}).get(name)
    source = (PATH.main / custom).resolve() if custom else folder / 'panels' / name / 'panel.npz'
    if not source.exists():
        if custom:
            raise FileNotFoundError(source)
        # The generated panel needs a valid default split before any snapshot is written.
        chronological_split(len(expected))
        services().check_rl_priority()
        prepare_real_data(RealDataConfig(config['alpha'], start, end, source.parent))
    manifest = json.loads(source.with_name('manifest.json').read_text())
    digest = _digest(source)
    if manifest.get('panel_sha256') != digest or manifest['audit']['alpha']['expression'] != config['alpha']:
        raise ValueError(f'Snapshot data or signal fingerprint mismatch for {name}')
    p = PanelData.load_npz(source)
    if not np.array_equal(p.decision_dates, expected):
        raise ValueError(f'Snapshot {name} does not cover every requested decision day {start}–{end}')
    if not np.array_equal(p.return_end_dates, settlements):
        raise ValueError(f'Snapshot {name} must settle on the next trading day')
    if not p.is_execution_panel or p.schema_version != 4:
        raise ValueError(f'{name} requires a v4 next-open snapshot')
    return p, dict(sha256=digest, decisions=len(expected), alpha=manifest['audit']['alpha'],
                   warning_unverified=manifest['risk']['unverified_or_incomplete_dates'])


def _cost(bp: float) -> PortfolioConstraints:
    return PortfolioConstraints(extra_cost_bp=bp - 3.5)


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _array_account(data: dict) -> Account:
    return Account(np.asarray(data['weights'], dtype=np.float32), np.asarray(data['ages'], dtype=np.int32),
                   data['cash'], data['nav'], data['consecutive_skips'])


def _ridge(data: dict) -> Ridge:
    return Ridge(*(np.asarray(data[key]) for key in ('center', 'spread', 'coefficient', 'intercept', 'scale')))


def _state_row(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in ('target_indices', 'target_weights', 'held')}


def _load_ledger(path: Path, identity: str) -> dict:
    data = _read(path) if path.exists() else {'fingerprint': identity}
    if data['fingerprint'] != identity:
        raise ValueError(f'Resume inputs changed for {path.name}')
    return data


def _replay(m: DayMarket, directory: Path, identity: str, name: str, stop: int, *,
            kind: Literal['robust', 'threshold', 'single', 'multi', 'tilt'] = 'robust',
            model: Ridge | None = None, horizon: int = 0, threshold: float = 0,
            amplitude: float = 0.25, fixed_action: np.ndarray | None = None,
            base: list[dict] | None = None, initial: Account | None = None) -> tuple[list[dict], Account]:
    path = directory / (name + '.json')
    ledger = _load_ledger(path, identity)
    rows = ledger.get('rows', [])
    account = _array_account(ledger['account']) if 'account' in ledger else initial
    for start in range(len(rows), stop, CHUNK):
        services().check_rl_priority()
        new, account = replay(m, start, min(start + CHUNK, stop), kind=kind, model=model, horizon=horizon,
                              threshold=threshold, amplitude=amplitude, fixed_action=fixed_action,
                              base=base, account=account)
        rows.extend(new)
        write_json(path, dict(fingerprint=identity, rows=rows, account=asdict(account)))
        services().check_rl_priority()
    if account is None:
        raise ValueError(f'Empty account replay for {name}')
    return rows, account


def _labels(m: DayMarket, directory: Path, identity: str, stop: int) -> dict:
    path = directory / 'labels.json'
    ledger = _load_ledger(path, identity)
    start_at = ledger.get('next', 0)
    swaps = ledger.get('swap', [])
    tilts = ledger.get('tilt', [])
    account = _array_account(ledger['account']) if 'account' in ledger else Account.empty(m.panel.n_stocks)
    base, _ = _replay(m, directory, identity, 'training-robust', stop)
    for start in range(start_at, stop, CHUNK):
        services().check_rl_priority()
        end = min(start + CHUNK, stop)
        for i in range(start, end):
            goal = tape_target(base[i], m.panel.n_stocks)
            size = m.panel.n_stocks
            swaps.extend((i, x, [float(item) if np.isfinite(item) else None for item in y])
                         for x, y in swap_labels(m, i, account, goal, stop))
            if i + 1 < stop:
                tilt = tilt_labels(m, i, account, goal, stop, tape_target(base[i + 1], size))
                if tilt is not None:
                    tilts.append((i, *tilt))
            ix, fill = m.execute(i, account.weights, account.cash, goal)
            account.update(ix, fill)
        ledger = dict(fingerprint=identity, next=end, account=asdict(account), swap=swaps, tilt=tilts)
        write_json(path, ledger)
        if start % (4 * CHUNK) == 0:
            progress('top50', f'{directory.name}: counterfactuals {end}/{stop} dates')
        services().check_rl_priority()
    return ledger


class AccountMetrics(TypedDict):
    net: float
    turnover: float
    drawdown: float
    yearly: dict[str, dict[str, float]]
    fees: float
    swaps: int
    skipped: int



class Comparison(TypedDict):
    own: AccountMetrics
    reference: AccountMetrics
    delta_pp: float
    dates: list[int]
    days: int
    quarterly: NotRequired[dict[str, float]]
    reference_quarterly: NotRequired[dict[str, float]]
    paired: NotRequired[list[dict]]
    simple_rule_delta_pp: NotRequired[float]


def _summary(rows: list[dict], base: list[dict], *, intervals: bool = True) -> Comparison:
    def returns(trajectory):
        return np.asarray([row['period_return'] for row in trajectory], dtype=float)

    def metrics(trajectory: list[dict]) -> AccountMetrics:
        r = returns(trajectory)
        nav = np.cumprod(1 + r)
        peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
        by_year: dict[str, dict[str, float]] = {}
        dates = np.asarray([row['date'] for row in trajectory])
        turnover = np.asarray([row['turnover'] for row in trajectory])
        for year in np.unique(dates // 10000):
            at = dates // 10000 == year
            by_year[str(year)] = {'return': float(np.prod(1 + r[at]) - 1), 'turnover': float(turnover[at].mean())}
        return AccountMetrics(net=float(nav[-1] - 1), turnover=float(turnover.mean()), drawdown=float(np.min(nav / peak - 1)),
                    yearly=by_year, fees=sum(row['cost'] for row in trajectory),
                    swaps=sum(len(row['swaps']) for row in trajectory),
                    skipped=sum(int(row['skipped']) for row in trajectory))

    if not rows or [r['date'] for r in rows] != [r['date'] for r in base]:
        raise ValueError('Strategy and reference dates must match')
    own, ref = metrics(rows), metrics(base)
    result = Comparison(own=own, reference=ref, delta_pp=(own['net'] - ref['net']) * 100,
                  dates=[rows[0]['date'], rows[-1]['date']], days=len(rows))
    if intervals:
        result.update(quarterly=quarter_returns(rows), reference_quarterly=quarter_returns(base),
                      paired=[bootstrap_relative(returns(rows), returns(base), block) for block in (5, 10, 20)])
    return result


def research_gate(primary: dict, stress: dict, full_development: bool) -> dict:
    """Apply all five preregistered checks on the primary pool."""
    own, ref = primary['own'], primary['reference']
    years = own['yearly']
    checks = {
        'net_gain': primary['delta_pp'] >= 1,
        'positive_years': sum(y['return'] > ref['yearly'][k]['return'] for k, y in years.items()) >= 2,
        'turnover': own['turnover'] <= 1.10 * ref['turnover']
        and all(y['turnover'] <= 1.10 * ref['yearly'][k]['turnover'] for k, y in years.items()),
        'drawdown': own['drawdown'] >= ref['drawdown'] - 0.02,
        'cost_stress': stress['delta_pp'] > 0,
    }
    return dict(checks=checks, full_development=full_development,
                passed=full_development and all(checks.values()))


def _fit(m: DayMarket, validation: DayMarket, directory: Path, identity: str) -> dict:
    path = directory / 'frozen.json'
    if path.exists():
        return _load_ledger(path, identity)
    rows = _labels(m, directory, identity, m.panel.n_steps)
    control, _ = _replay(validation, directory, identity, 'validation-robust', validation.panel.n_steps)
    swap = rows['swap']
    tilt = rows['tilt']
    x = np.asarray([r[1] for r in swap])
    y = np.asarray([r[2] for r in swap], dtype=float)
    # Train using complete training-only labels for all candidate horizons.
    complete = np.isfinite(y).all(1)
    model = Ridge.fit(x[complete], y[complete], 1.0)
    weighting = Ridge.fit(np.asarray([r[1] for r in tilt]), np.asarray([r[2] for r in tilt]), 1.0)
    choices = []
    for h, horizon in enumerate(HORIZONS):
        for bp in (0, 1, 3):
            threshold = bp / 10000
            each = {}
            for kind in ('single', 'multi'):
                path_name = f'valid-{kind}-{horizon}-{bp}'
                r, _ = _replay(validation, directory, identity, path_name, validation.panel.n_steps,
                               kind=cast(Literal['single', 'multi'], kind), model=model, horizon=h, threshold=threshold)
                each[kind] = _summary(r, control, intervals=False)
            eligible = all(s['own']['turnover'] <= 1.1 * s['reference']['turnover'] for s in each.values())
            score = sum(s['delta_pp'] for s in each.values()) / 2
            choices.append(dict(horizon=h, days=horizon, threshold=threshold, score=score, compatible=eligible, summary=each))
    choice = max((c for c in choices if c['compatible']), key=lambda c: c['score'], default=None)
    if choice is None or choice['score'] <= 0:
        choice = dict(horizon=0, days=1, threshold=1e9, score=0, compatible=True, summary={})
    tilts = []
    for amplitude in (0, 0.125, 0.25, 0.5):
        r, _ = _replay(validation, directory, identity, f'valid-tilt-{amplitude}', validation.panel.n_steps,
                       kind='tilt', model=weighting, amplitude=amplitude, base=control)
        stats = _summary(r, control, intervals=False)
        if amplitude == 0:
            for a, b in zip(r, control, strict=True):
                for key in ('nav', 'turnover', 'cost'):
                    if abs(a[key] - b[key]) > 1e-10:
                        raise ValueError(f'Zero weighting did not reproduce robust on {a["date"]}')
        if stats['own']['turnover'] <= 1.1 * stats['reference']['turnover']:
            tilts.append((stats['delta_pp'], amplitude))
    amplitude = max(tilts)[1]
    frozen = dict(fingerprint=identity, swap=asdict(model), tilt=asdict(weighting), choice=choice,
                  amplitude=amplitude, swap_samples=int(complete.sum()),
                  swap_decision_days=len({int(r[0]) for r in swap}), tilt_samples=len(tilt),
                  validation_timing=choices, validation_tilt=tilts)
    write_json(path, frozen)
    return frozen


def _full_development(settlements: np.ndarray) -> bool:
    # The first session is the first decision, so its return settles on session two.
    sessions = CALENDAR.range(20230101, 20251231, 'td', until_today=False)
    return len(sessions) > 1 and np.array_equal(settlements, sessions[1:])


def _holdout_end(config: dict, start: int) -> int | None:
    year_end = min(int(config.get('holdout_end', 20261231)), 20261231)
    today = int(CALENDAR.today())
    if min(today, year_end) <= start:
        return None
    days = np.asarray(CALENDAR.range(start, min(today, year_end), 'td', until_today=False), dtype=int)
    if len(days) < 2:
        return None
    # A settlement is usable only where both price sources and next-open constraints exist.
    available = set(map(int, DB.dates('trade', 'day'))) & set(map(int, DB.dates('trade', 'adjprice')))
    limits = set(map(int, DB.dates('trade', 'day_limit')))
    risk = set(map(int, DB.dates('models', 'tushare_cne5_exp')))
    source, alpha, _ = _alpha_source(config['alpha'])
    signal_dates = set(map(int, DB.dates(source, alpha)))
    usable_decisions = risk & signal_dates
    end = None
    for a, b in zip(days[:-1], days[1:], strict=True):
        if int(a) not in available or int(b) not in available or int(b) not in limits or int(a) not in usable_decisions:
            break
        end = int(a)
    return end


def _transfer_account(account: Account, source: PanelData, target: PanelData) -> Account:
    held = np.flatnonzero(account.weights > 0)
    ids = source.stock_ids[held]
    ix = np.searchsorted(target.stock_ids, ids)
    if np.any(ix >= target.n_stocks) or not np.array_equal(target.stock_ids[ix], ids):
        raise ValueError('Holdout security mapping omitted open positions at the handoff')
    carried = Account.empty(target.n_stocks)
    carried.weights[ix], carried.ages[ix] = account.weights[held], account.ages[held]
    carried.cash, carried.nav = account.cash, account.nav
    carried.consecutive_skips = account.consecutive_skips
    return carried


def _controls(m: DayMarket, folder: Path, identity: str, stop: int) -> dict:
    base, account = _replay(m, folder, identity, 'robust', stop)
    rule, _ = _replay(m, folder, identity, 'threshold', stop, kind='threshold')
    fixed, _ = _replay(m, folder, identity, 'fixed-tilt', stop, kind='tilt',
                       fixed_action=np.array([0, 0, -1, 0]), base=base)
    return dict(base=base, account=account, rule=rule, fixed=fixed)


def run_top50(config: dict) -> dict:
    """Fit on each pool separately, test both directions, and open the holdout only after qualification."""
    folder = (PATH.main / config['output_root']).resolve()
    report_dir = folder / 'summary'
    report_dir.mkdir(parents=True, exist_ok=True)
    progress('top50', f'Research output: {folder}')
    spans = {k: tuple(map(int, config[k])) for k in ('train', 'valid', 'development')}
    if not (spans['train'][1] < spans['valid'][0] <= spans['valid'][1] < spans['development'][0]):
        raise ValueError('Training, validation and development decisions must be disjoint')
    panels, audits = {}, {}
    for name, (start, end) in spans.items():
        services().check_rl_priority()
        panels[name], audits[name] = _snapshot(config, name, folder, start, end)
    lifetime_stop = int(config.get('development_settlement_cutoff', 20260101))
    stop = {name: int(np.searchsorted(p.return_end_dates, cutoff)) for (name, cutoff), p in
            zip((('train', spans['valid'][0]), ('valid', spans['development'][0]), ('development', lifetime_stop)),
                (panels['train'], panels['valid'], panels['development']), strict=True)}
    if not all(stop.values()):
        raise ValueError('A research segment has no in-segment settlements')
    source_id = fingerprint({p.name: _digest(p) for p in Path(__file__).parent.glob('*.py')})
    groups, fitted, ids, pool_audits = {}, {}, {}, {}
    for pool in POOLS:
        groups[pool] = {k: intersection(v) for k, v in panels.items()} if pool == 'intersection' else panels
        pool_masks = {k: hashlib.sha256(v.investable.tobytes()).hexdigest() for k, v in groups[pool].items()}
        identity = fingerprint(dict(config=config, source=source_id, panels=audits, masks=pool_masks, stop=stop))
        ids[pool] = identity
        pool_audits[pool] = dict(masks=pool_masks, fingerprint=identity)
        train = _trim(groups[pool]['train'], stop['train'])
        valid = _trim(groups[pool]['valid'], stop['valid'])
        fitted[pool] = _fit(DayMarket(train, _cost(6.5)), DayMarket(valid, _cost(6.5)), folder / pool, identity)
        progress('top50', f'{pool}: fitted and frozen on pre-2023 data')
    matrix, accounts, trajectories = {}, {}, {}
    n = stop['development']
    for dst in POOLS:
        p = groups[dst]['development']
        for cost in COSTS:
            services().check_rl_priority()
            eval_folder = folder / dst / f'cost-{cost}'
            m = DayMarket(p, _cost(cost))
            control = _controls(m, eval_folder, ids[dst], n)
            base = control['base']
            ref_key = f'{dst}/{cost}'
            accounts[ref_key] = control['account']
            trajectories[ref_key + '/robust'] = [_state_row(r) for r in base]
            for k in ('rule', 'fixed'):
                trajectories[ref_key + '/' + k] = [_state_row(r) for r in control[k]]
                matrix[ref_key + '/' + k] = _summary(control[k], base)
            for src in POOLS:
                fit = fitted[src]
                ident = fingerprint([ids[src], ids[dst], fit])
                choice = fit['choice']
                for arm in ARMS:
                    mode = cast(Literal['single', 'multi', 'tilt'], arm)
                    key = f'{src}/{dst}/{cost}/{arm}'
                    result, account = _replay(m, eval_folder, ident, f'{src}-{arm}', n, kind=mode,
                                              model=_ridge(fit['tilt' if arm == 'tilt' else 'swap']),
                                              horizon=choice['horizon'], threshold=choice['threshold'],
                                              amplitude=fit['amplitude'], base=base if arm == 'tilt' else None)
                    matrix[key] = _summary(result, base)
                    reference = control['fixed' if arm == 'tilt' else 'rule']
                    matrix[key]['simple_rule_delta_pp'] = _summary(result, reference, intervals=False)['delta_pp']
                    accounts[key], trajectories[key] = account, [_state_row(r) for r in result]
            progress('top50', f'{dst}: {cost} bp complete, {n} settlements')
    full = config.get('full_development') is True and _full_development(
        panels['development'].return_end_dates[:n])
    gates = {a: research_gate(matrix[f'intersection/intersection/6.5/{a}'],
                              matrix[f'intersection/intersection/8.5/{a}'], full) for a in ARMS}
    freeze = dict(gates=gates, research_models=ids, development_cutoff=lifetime_stop,
                  frozen_model_sha256={pool: _digest(folder / pool / 'frozen.json') for pool in POOLS})
    path = folder / 'holdout-freeze.json'
    if path.exists() and _read(path) != freeze:
        raise ValueError('Saved 2026 selection does not match this run')
    write_json(path, freeze)
    selected = [a for a in ARMS if gates[a]['passed']]
    holdout: dict = dict(status='not_eligible' if full else 'development_only', verified_upstream=False)
    if selected:
        holdout, held_trajectories = _holdout(
            config, folder, groups['intersection']['development'], n, accounts, fitted['intersection'], selected, freeze)
        if held_trajectories:
            _write_csv(report_dir / 'holdout_daily.csv', held_trajectories)
    result = dict(data=audits | pool_audits, selection={k: {key: value for key, value in v.items() if key not in ('swap', 'tilt')}
                  for k, v in fitted.items()}, results=matrix, gates=gates, holdout=holdout,
                  scheduling=config.get('scheduling_provenance'), production_ready=False)
    write_json(report_dir / 'summary.json', result)
    _write_csv(report_dir / 'daily.csv', trajectories)
    from .top50_report import render
    render(report_dir, result, trajectories)
    return result


def _trim(panel: PanelData, n: int) -> PanelData:
    from dataclasses import fields, replace

    return replace(panel, **{f.name: value[:n] for f in fields(panel)
                             if f.name != 'stock_ids' and isinstance(value := getattr(panel, f.name), np.ndarray)})


def _holdout(config: dict, folder: Path, previous: PanelData, stop: int, accounts: dict, fitted: dict,
             selected: list[str], freeze: dict) -> tuple[dict, dict]:
    # The last development settlement is also the next decision, with actual holdings known.
    start = int(previous.return_end_dates[stop - 1])
    span = folder / 'holdout-span.json'
    read = _read(span) if span.exists() else {}
    end = read.get('end') or _holdout_end(config, start)
    if end is None:
        return dict(status='data_unavailable', selected=selected, verified_upstream=False), {}
    try:
        panel, audit = _snapshot(config, 'holdout', folder, start, end)
        write_json(span, dict(start=start, end=end))
        panel = intersection(panel)
    except (ValueError, OSError) as exc:
        return dict(status='data_unavailable', selected=selected, verified_upstream=False, error=str(exc)), {}
    try:
        initials = {key: _transfer_account(accounts[key], previous, panel) for cost in COSTS
                    for key in [f'intersection/{cost}', *(f'intersection/intersection/{cost}/{arm}' for arm in selected)]}
    except ValueError as exc:
        return dict(status='data_unavailable', selected=selected, verified_upstream=False, error=str(exc)), {}
    identity = fingerprint([freeze, audit, hashlib.sha256(panel.investable.tobytes()).hexdigest()])
    results, trace = {}, {}
    folder = folder / 'holdout'
    for cost in COSTS:
        m = DayMarket(panel, _cost(cost))
        base_key = f'intersection/{cost}'
        base, _ = _replay(m, folder, identity, f'{cost}-robust', panel.n_steps,
                          initial=initials[base_key])
        trace[f'{cost}/robust'] = base
        for arm in selected:
            choice = fitted['choice']
            output, _ = _replay(m, folder, identity, f'{cost}-{arm}', panel.n_steps,
                                kind=cast(Literal['single', 'multi', 'tilt'], arm),
                                model=_ridge(fitted['tilt' if arm == 'tilt' else 'swap']),
                                horizon=choice['horizon'], threshold=choice['threshold'], amplitude=fitted['amplitude'],
                                base=base if arm == 'tilt' else None,
                                initial=initials[f'intersection/intersection/{cost}/{arm}'])
            results[f'{cost}/{arm}'] = _summary(output, base)
            trace[f'{cost}/{arm}'] = output
    return dict(status='frozen_replay_completed', selected=selected, verified_upstream=False, data=audit, results=results), trace


def _write_csv(path: Path, trajectories: dict) -> None:
    temp = path.with_suffix('.tmp')
    keys = ('date', 'period_return', 'nav', 'turnover', 'cost', 'buy_notional', 'sell_notional',
            'rejected_buys', 'rejected_sells', 'skipped', 'swaps')
    with temp.open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(('account', *keys))
        for name, rows in trajectories.items():
            writer.writerows((name, *(row[key] for key in keys)) for row in rows)
    temp.replace(path)
