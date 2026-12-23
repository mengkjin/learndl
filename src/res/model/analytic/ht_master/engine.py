"""Manual replay against frozen model directories. No write to factors or deployed predictions."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd

from src.data.util.prices.adjusted import cached_listing_description
from src.proj import CALENDAR, DB, Logger, PATH
from src.proj.db import Save
from src.res.model.runtime.config.parameter_input import get_config_dict
from src.res.model.runtime.final_source import FinalSource
from src.shared.model_manifest import ModelManifest
from src.shared.model_provenance import metadata_path, read_properties
from .metrics import diagnose, segment, summarize
from .portfolio import Book, execution
from .signals import BRANCHES, GROUPS, combine, daily_controls

__all__ = ['evaluate']

_BASELINES = {'master_day_alpha158': 'master@master_day_alpha158@1', 'gru_day_new': 'gru@gru_day_new@2'}
_SOURCES = {'vendor': ('sellside', 'huatai.master_combined', 'master_combined'),
            'price_volume_nn': ('sellside', 'huatai.dl_factors', 'price_volume_nn'),
            'hy_scores_v5': ('sellside', 'huayuan.scores_v5', 'scores_v5'),
            'df_scores_v3': ('sellside', 'dongfang.scores_v3', 'pred'),
            'gru_day_V1': ('pred', 'gru_day_V1', 'gru_day_V1')}


def _snapshot(base: Path) -> tuple[str, str]:
    identity = read_properties(metadata_path(base, 'property.jsonl')).get('build', {})
    manifest = ModelManifest.read(metadata_path(base, 'model_manifest.json'))
    return identity.get('fingerprint', ''), manifest.artifact_digest()


def _resolve(builds: Mapping[str, Sequence[int]], baselines: dict[str, str]):
    if set(builds) - set(BRANCHES) or not builds:
        raise ValueError(f'Expected branches from {BRANCHES}')
    reserved = set(BRANCHES) | set(GROUPS) | set(_SOURCES) | {'daily_three', 'daily_original', 'daily_rebuilt'}
    if set(baselines) & reserved:
        raise ValueError('Reserved baseline name')
    rows = []
    sources: dict[str, list[FinalSource]] = {}
    for key, indices in builds.items():
        if not indices or len(set(indices)) != len(indices) or any(i < 1 for i in indices):
            raise ValueError(f'Invalid build numbers for {key}')
    refs = {key: [f'ht_master@{key}@{i}' for i in indices] for key, indices in builds.items()}
    refs.update({key: [ref] for key, ref in baselines.items()})
    for key, group in refs.items():
        seeds = set()
        for ref in group:
            source = FinalSource.parse(f'model_pred@{ref}@0@best@pred.0')
            row = {'signal': key, 'source': source.expression}
            try:
                base, = source.validate()
            except FileNotFoundError as exc:
                Logger.warning(str(exc))
                rows.append(row | {'status': str(exc)})
                continue
            seed = get_config_dict(base / 'configs' / 'model.yaml').get('env.random_seed')
            if key in builds and (seed is None or seed in seeds):
                raise ValueError(f'{ref} has absent or repeated seed {seed}')
            seeds.add(seed)
            fingerprint, digest = _snapshot(base)
            sources.setdefault(key, []).append(source)
            rows.append(row | {'status': 'ready', 'seed': seed, 'fingerprint': fingerprint,
                               'manifest': digest})
    if not set(sources).intersection(BRANCHES):
        raise FileNotFoundError('No trained HTM build available for evaluation')
    return sources, pd.DataFrame(rows)


def _external(date: int, key: str) -> pd.Series:
    if key == 'vendor' and date > 20261116:
        return pd.Series(dtype=float)
    src, table, column = _SOURCES[key]
    frame = DB.load(src, table, date, closest=False, vb_level='never')
    if frame.empty and key == 'df_scores_v3':
        frame = DB.load(src, 'huayuan.scores_v3', date, closest=False, vb_level='never')
        column = 'scores_v3'
    if frame.empty:
        return pd.Series(dtype=float)
    if 'date' in frame:
        frame = frame[frame.date.astype(int) == date]
    return frame.loc[~frame.secid.duplicated(keep=False)].set_index('secid')[column].replace(
        [np.inf, -np.inf], np.nan).dropna()


def _regimes(dates: list[int]) -> dict[int, str]:
    frame = DB.load('index_daily', '000985.CSI', vb_level='never')
    idx = frame['trade_date' if 'trade_date' in frame else 'date'].astype(int)
    calendar = CALENDAR.range(CALENDAR.td(dates[0], -19).as_int(), dates[-1])
    trailing = frame.set_index(idx)['pct_chg'].reindex(calendar).rolling(20).sum()
    return {int(d): 'unknown' if pd.isna(r) else ('up' if r >= 0 else 'down') for d, r in zip(calendar, trailing.to_numpy(), strict=True)}


def _save(frame: pd.DataFrame, path: Path) -> None:
    if not Save.df(frame.reset_index(drop=True), path, vb_level='never'):
        raise OSError(f'Cannot save HTM research output {path}')


def _series(source: FinalSource, dates: list[int], refresh: bool) -> pd.Series:
    frame = source.frame(np.asarray(dates), refresh=refresh)
    return frame.set_index(['date', 'secid']).value.astype('float32').sort_index()


def _inputs(sources: dict[str, list[FinalSource]], dates: list[int], refresh: bool):
    inputs = {}
    for name, group in sources.items():
        frame = pd.concat([_series(source, dates, refresh) for source in group], axis=1, ignore_index=True)
        inputs[name] = {int(v.index[0][0]): v.droplevel('date') for _, v in frame.groupby(level='date')}
    return inputs


def evaluate(start: int = 20170103, end: int = 0, *, builds: Mapping[str, Sequence[int]] | None = None,
             baselines: dict[str, str] | None = None, refresh: bool = False) -> Path:
    """Read only strictly prior checkpoints, with separately versioned research outputs."""
    last = int(DB.max_date('trade', 'day', use_alt=True))
    end = end or last
    dates = CALENDAR.range(start, end).tolist()
    if not dates or end > last:
        raise ValueError(f'Invalid evaluation interval, latest available day is {last}')
    builds = {name: (1,) for name in BRANCHES} if builds is None else builds
    baselines = _BASELINES if baselines is None else baselines
    sources, snapshot = _resolve(builds, baselines)
    parent = PATH.rslt_custom / 'ht_master'
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f'{start}_{end}_', dir=parent))
    _save(snapshot, output / 'builds.csv')
    names = [*BRANCHES, *GROUPS, 'vendor', 'price_volume_nn', *baselines,
             'daily_three', 'daily_original', 'daily_rebuilt']
    books: dict[str, Book] = {}
    matched: dict[str, Book] = {}
    paired = []
    next_close = {d: dates[i + 1] for i, d in enumerate(dates[:-1])}
    expiries = {h: dict(zip(dates, dates[h + 1:])) for h in (10, 20)}
    regimes = _regimes(dates)
    listings = cached_listing_description().loc[:, ['secid', 'list_dt']].dropna().sort_values('list_dt')
    listed = pd.Series(dtype='datetime64[ns]')
    last_listing = 0
    records, diagnostics = [], []
    last_period = None

    @lru_cache(maxsize=24)
    def quotes(date: int) -> pd.DataFrame:
        bars = DB.load('trade', 'day', date, use_alt=True, vb_level='never')
        if bars.empty or bars.secid.duplicated().any():
            raise ValueError(f'Missing or duplicate daily quotes at {date}')
        return execution(bars.set_index('secid'))

    for year, group in groupby(dates, key=lambda d: d // 10000):
        days = list(group)
        inputs = _inputs(sources, days, refresh)
        annual = []
        for d in days:
            ids = quotes(d).price.dropna().index.sort_values()
            seeds = {key: series[d] for key, series in inputs.items() if key in BRANCHES and d in series}
            signals = combine(seeds, ids)
            external = {key: _external(d, key) for key in _SOURCES}
            vendor = external['vendor'].index
            for key in baselines:
                values = inputs.get(key, {}).get(d)
                external[key] = pd.Series(dtype=float) if values is None else values.iloc[:, 0]
            scores = pd.concat([signals, pd.DataFrame(external, index=ids)], axis=1)
            scores = pd.concat([scores, daily_controls(d, scores)], axis=1)
            risk = DB.load('models', 'tushare_cne5_exp', d, vb_level='never').set_index('secid')
            # A reused stock code refers to its most recent listing known by this close.
            until = int(listings.list_dt.searchsorted(d, side='right'))
            if until > last_listing:
                known = listings.iloc[:until].drop_duplicates('secid', keep='last').set_index('secid')
                listed = pd.to_datetime(known.list_dt.astype(int).astype(str), format='%Y%m%d', errors='coerce')
                last_listing = until
            age = (pd.Timestamp(str(d)) - listed.reindex(ids)).dt.days
            counts = signals.branches
            active = signals[list(BRANCHES)].notna().any()
            info = {'date': d, 'period': segment(d), 'universe': len(ids), 'vendor_count': len(vendor),
                    'vendor_with_quote': len(vendor.intersection(ids)), 'rebuilt': int(counts.gt(0).sum()),
                    'all_nine': int(counts.eq(9).sum()), 'vendor_rebuilt': int(counts.reindex(vendor).gt(0).sum()),
                    'vendor_nine': int(counts.reindex(vendor).eq(9).sum()),
                    'unavailable_branches': ','.join(active.index[~active]),
                    'missing_controls': ','.join(k for k, v in external.items() if not len(v))}
            info['coverage'] = counts.gt(0).mean()
            info['nine_rate'] = counts.eq(9).mean()
            if len(vendor):
                info['vendor_coverage'] = counts.reindex(vendor).gt(0).mean()
                info['vendor_nine_rate'] = counts.reindex(vendor).eq(9).mean()
            for label, mask in [('new', age.between(0, 89)), ('recent', age.between(90, 364)),
                                ('older', age.ge(365)), ('unknown', age.isna())]:
                info[label] = int(mask.sum())
                info[label + '_covered'] = int(counts[mask].gt(0).sum())
            diagnostics.append(info)
            annual.append(signals.assign(date=d, age_days=age, vendor_member=ids.isin(vendor))
                          .rename_axis('secid').reset_index())
            # Neither the next close nor subsequent returns enter signal construction.
            next_day = next_close.get(d)
            if segment(d) != last_period:
                last_period = segment(d)
                books = {name: Book() for name in names}
                matched = {key: Book() for key in ('daily_three', 'daily_rebuilt', 'daily_original')}
            tradable = next_day is not None and segment(next_day) == segment(d)
            forward = {}
            for horizon, ends in expiries.items():
                expiry = ends.get(d)
                if next_day and expiry and segment(expiry) == segment(d):
                    forward[horizon] = quotes(expiry).price / quotes(next_day).price - 1
                else:
                    forward[horizon] = pd.Series(dtype=float)
            metrics = diagnose(scores, risk, forward, names)
            for name in names:
                trade = {}
                if tradable and next_day is not None:
                    signal = scores[name].dropna()
                    target = signal.nlargest(50).index if len(signal) else None
                    trade = books[name].step(next_day, quotes(next_day), target)
                records.append({'signal': name, 'period': segment(d), 'date': d, 'year': year,
                                'execution_date': next_day if tradable else None, 'market': regimes[d], 'all': 'all',
                                'net': np.nan, **metrics[name], **trade})
            if tradable and next_day is not None:
                # Rebalance all control books together. On a gap they all mark to market and hold.
                keys = ['daily_three', 'daily_rebuilt']
                if segment(d) != 'post':
                    keys.append('daily_original')
                common = bool(scores[keys].notna().any().all())
                row = {'date': d, 'period': segment(d), 'execution_date': next_day, 'rebalance': common}
                for key in keys:
                    target = scores[key].dropna().nlargest(50).index if common else None
                    values = matched[key].step(next_day, quotes(next_day), target)
                    row[key] = values.get('net', np.nan)
                paired.append(row)
        _save(pd.concat(annual, ignore_index=True), output / f'signals_{year}.feather')
        Logger.stdout(f'HTM completed {year}, {len(days)} dates')
        del inputs, annual
    _, final_snapshot = _resolve(builds, baselines)
    if not snapshot.equals(final_snapshot):
        raise RuntimeError(f'Model build changed during replay, discard partial output {output}')
    daily = pd.DataFrame(records)
    if not daily.loc[daily.signal == 'htm_combined', 'count'].sum():
        raise ValueError('No out-of-sample HTM predictions in the selected period')
    _save(pd.DataFrame(diagnostics), output / 'coverage.csv')
    if paired:
        aligned = pd.DataFrame(paired)
        for control in ('daily_three', 'daily_original'):
            if control in aligned:
                aligned['delta_vs_' + control] = aligned.daily_rebuilt - aligned[control]
        _save(aligned, output / 'paired.csv')
    _save(daily, output / 'daily.csv')
    _save(summarize(daily), output / 'summary.csv')
    Logger.stdout(f'HTM research output {output}')
    return output
