"""Verify completed v4 receipts and inventory candidate files without changing the replay or production."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import file_digest, sha256
from itertools import batched
import json
from pathlib import Path
import sqlite3
import subprocess

import pandas as pd
import portalocker

from src.ops import financial_version_replay as replay
from src.ops.financial_replay_admission import REVIEWED_REPLAY, VALUES_HOLD
from src.ops.financial_replay_plan import acceptance_batch
from src.ops.financial_replay_review import verify_review
from src.ops.financial_version_replay import ReplayDifference
from src.ops.patch_ledger import git
from src.ops.tasks.readonly_sqlite import read_rows
from src.proj import DB, Logger, PATH
from src.proj.db import Load
from src.shared.file_ops import atomic_bytes, file_sha256, real_tree

__all__ = ['main']

_PHASES = ('values', 'components', 'composite', 'residuals')
_STAGES = ('inventory', *_PHASES, 'exposure', 'risk', 'labels', 'statistics', 'datablocks')


def _record(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ReplayDifference(f'Missing or linked receipt: {path}')
    record = json.loads(path.read_bytes())
    if not isinstance(record, dict):
        raise ReplayDifference(f'Invalid receipt: {path}')
    return record


def _identity(root: Path, baseline: Path, db: sqlite3.Connection) -> dict:
    marker = _record(root / 'generation.json')
    directories = {name: replay._path_identity(root / name) for name in replay._GENERATION_DIRS}
    if (marker != dict(baseline=str(baseline), directories=directories)
            or any((root / name).is_symlink() or not (root / name).is_dir() for name in directories)):
        raise ReplayDifference('Replay generation or overlay identity changed')
    scope = replay._frozen_admission(db)
    computed = _record(root / 'computed.json')
    if (computed['state'] != 'complete' or not computed['factor_sequence'] or not computed['detail']
            or any(computed.get(key) != value for key, value in scope.items())
            or not all(scope[key] for key in ('inputs', 'versions', 'indicator_import', 'financial_source'))):
        raise ReplayDifference('Computed receipt differs from admission')
    head = git(PATH.main, 'rev-parse', 'HEAD').decode().strip()
    replay._policy.cache_clear()
    commit = replay._generation_commit(root, head)
    policy = replay._policy(root)
    replay._verify_frozen_st(root, scope)
    adjusted = root.name == replay._ADJUSTED_GENERATION
    if adjusted != (scope.get('returns', {}).get('adjfactor_mode') == 'reviewed') or (adjusted and 'full_cne5_v1' not in scope):
        raise ReplayDifference('Adjustment admission does not match the generation')
    if 'full_cne5_v1' in scope and scope['full_cne5_v1'] != replay._cne5_sources(baseline):
        raise ReplayDifference('Frozen CNE5 inputs changed')
    if 'full_cne5_v1' in scope:
        from src.shared.numeric.return_version import RETURN_VERSION

        returns = scope.get('returns', {})
        supplement = git(PATH.main, 'show', f'{commit}:.resources/default_data/supplement/adjfactor/records.json')
        if adjusted:
            from src.data.util.prices.supplement import AdjfactorBook, read_quotes
            from src.ops.maintenance_jobs.financial_adjustments import _original, review_scope, reviewed_quotes
            from src.ops.maintenance_jobs.financial_bse import verify_visible
            from src.ops.maintenance_jobs.financial_bse_dependents import verify_risks
            from src.ops.maintenance_jobs.financial_consensus import report_digest
            from src.ops.maintenance_jobs.financial_price_history import PriceHistory

            if scope.get('analyst_reports') != report_digest(scope['through'], baseline):
                raise ReplayDifference('Analyst reports differ from frozen admission')
            replay._check_adjusted_layer(root, db, returns, complete=True)
            book = AdjfactorBook(content=supplement)
            history = PriceHistory(book, baseline / 'first240.zip', policy['review_asof'], scope['through'])
            content = git(PATH.main, 'show', f'{commit}:.resources/default_data/supplement/adjfactor/closed_listing.json')
            if sha256(content).hexdigest() != history.sources['closed']:
                raise ReplayDifference('Historical price evidence changed since the frozen commit')
            verify_visible(baseline, root / 'data-upper')
            verify_risks(baseline, root / 'data-upper')
            if review_scope(policy, book, baseline, _frozen_dates(baseline, scope['through']), history) != returns:
                raise ReplayDifference('Frozen adjustment evidence or dependent dates changed')
            history.verify_published(lambda day: _original(baseline, day), lambda **_: None)
            for day in returns['targets']['trade/day']:
                path = root / replay._upper_path(DB.DBPath.PathExact('trade', 'day', day))
                actual = read_quotes(day, path=real_tree(path))
                try:
                    expected = reviewed_quotes(book, baseline, returns, day, history)
                    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
                except AssertionError as exc:
                    raise ReplayDifference(f'Invalid reviewed quote shadow: {day}') from exc
        elif (returns.get('return_version') != RETURN_VERSION or returns.get('adjfactor_mode') != 'frozen_raw'
                or returns.get('supplement') != sha256(supplement).hexdigest()):
            raise ReplayDifference('Frozen return or adjustment policy changed')
        if scope.get('quotes') != replay._quote_digest(_frozen_dates(baseline, scope['through']), baseline, adjusted=adjusted):
            raise ReplayDifference('Frozen CNE5 quotes changed')
    formula = baseline / 'formula.sqlite'
    if (commit != scope['commit'] or policy.get('numeric_review') != 'before_acceptance'
            or (baseline / 'snapshot-id').read_text().strip() != scope['source']
            or formula.is_symlink() or scope['formula'] != policy['formula_sha256']
            or _record(root / 'formula-carry.json') != policy['formula_carry']):
        raise ReplayDifference('Frozen snapshot, policy or formula scope changed')
    with formula.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != scope['formula']:
            raise ReplayDifference('Frozen formula ledger changed')
    scan = root / 'pit-scan'
    frozen = scope.copy()
    expected = frozen.pop('pit_scan')
    if (scan.is_symlink() or not replay._confirmed_report(scan, replay._scan_request(commit, root, baseline))
            or replay._scan_approval(scan, frozen) != expected
            or (root / 'disclosure-boundaries.json').read_bytes() != (scan / 'disclosures.json').read_bytes()):
        raise ReplayDifference('PIT report or disclosure boundaries changed')
    return scope


def _frozen_dates(baseline: Path, through: int) -> list[int]:
    """Use only the trading calendar that was mounted in this generation."""
    path = DB.DBPath.PathExact('information', 'calendar').relative_to(PATH.data)
    frame = Load.pandas(real_tree(baseline / 'data' / path), missing_ok=False, key_column=None)
    dates = frame.loc[frame['trade'].eq(1) & frame['calendar'].le(through), 'calendar'].tolist()
    if len(dates) < 11 or dates[-1] != through or dates != sorted(set(dates)):
        raise ReplayDifference('Incomplete frozen trading calendar')
    return dates


def _downstream(ledger: Path, publications: set[str], plan: dict, dates: list[int], *, full_cne5: bool = False,
                adjustment: dict | None = None) -> None:
    """Rebuild expected outputs from stage plans even when a publication and its file both vanished."""
    def records(phase: str, stage: str) -> dict:
        rows = read_rows(ledger, 'SELECT item,value FROM checkpoints WHERE stage=?',
                         (f'{REVIEWED_REPLAY}_{phase}/{stage}',), strict=True)
        return {key: json.loads(value) for key, value in rows}

    def completed(phase: str, stage: str, expected: set[str] | None = None) -> set[str]:
        items = records(phase, stage)
        if (expected is not None and items.keys() != expected) or any(v is not True for v in items.values()):
            raise ReplayDifference(f'Incomplete downstream receipts: {phase}/{stage}')
        return set(items)

    def require(src: str, key: str, day: int | None = None) -> None:
        path = DB.DBPath.PathExact(src, key, day)
        if replay._upper_path(path) not in publications:
            raise ReplayDifference(f'Missing downstream publication: {src}/{key}/{day}')

    if adjustment is not None:
        from src.ops.maintenance_jobs.financial_adjustments import PRICE_FACTORS, outputs

        inputs = dict(through=dates[-1], review_asof=adjustment['review_asof'],
                      supplement=adjustment['supplement'], plan=adjustment['plan'])
        if (records('adjfactor', 'scope').get('inputs') != inputs
                or records('adjfactor', 'quote_delta') != adjustment['delta']
                or not set(PRICE_FACTORS) <= set(plan['groups']['components'])):
            raise ReplayDifference('Incomplete adjustment scope, quote deltas or price factors')
        if 'bse' in adjustment:
            from src.ops.maintenance_jobs.financial_bse import DAYS, TABLES

            if records('bse', 'scope') != {'inputs': adjustment['bse']}:
                raise ReplayDifference('BSE input scope differs from frozen admission')
            completed('bse', 'complete', {'bse'})
            completed('bse', 'installed', {f'{key}/{day}' for day in DAYS for key in TABLES})
            for day in DAYS:
                for key in TABLES:
                    require('trade', key, day)
        completed('adjfactor', 'complete', {'adjfactor'})
        required_outputs = set()
        for src, key, day in outputs(adjustment):
            require(src, key, day)
            required_outputs.add(f'{src}/{key}' + (f'/{day}' if day is not None else ''))
        completed('adjfactor', 'rebuilt', required_outputs)
        index_dates = adjustment['targets'].get('index_daily_custom/microcap_400', [])
        if set(records('adjfactor', 'microcap')) != set(map(str, index_dates)):
            raise ReplayDifference('Incomplete adjusted index coverage')

    exposure = records('exposure', 'scope')
    chronology = exposure['chronology']
    exposures = set(map(str, chronology['exposures']))
    regressions = set(map(str, chronology['regressions']))
    risk = set(map(str, records('risk', 'scope')['risk']))
    if (not exposures or not regressions or not regressions <= risk
            or regressions != set(map(str, exposure['regression']))
            or regressions != records('exposure', 'st_sample').keys()
            or not exposures <= records('exposure', 'st_estuniv').keys()):
        raise ReplayDifference('Incomplete CNE5 chronology or ST coverage')
    completed('exposure', 'chronology', exposures | regressions | {'complete'})
    completed('exposure', 'regression_writes', regressions)
    completed('exposure', 'regression_done', regressions)
    if adjustment is not None:
        completed('exposure', 'residual_returns', regressions)
    completed('risk', 'risk', risk | {'complete'})
    changed = completed('exposure', 'exposure_writes')
    if full_cne5:
        from src.res.risk.cne5 import TuShareCNE5_Calculator
        from src.shared.numeric.ht_master import COLUMNS

        panels = records('datablocks', 'scope')['ht_panels']
        if set(panels) != set(COLUMNS):
            raise ReplayDifference('Incomplete CNE5 panel inventory')
        completed('datablocks', 'ht_panels', {f'{k}/{d}' for k, days in panels.items() for d in days})
        for key, days in panels.items():
            for day in days:
                require('exposure', key, day)
        start = TuShareCNE5_Calculator.START_DATE
        expected = {str(d) for d in dates if d >= start}
        if (chronology.get('full_cne5_v1') != [start, dates[-1]]
                or not expected or not changed == exposures == regressions == risk == expected):
            raise ReplayDifference('Incomplete full CNE5 history')
    if not changed <= exposures:
        raise ReplayDifference('Unexpected exposure write')
    for days, keys in ((changed, ('exp',)), (regressions, ('coef', 'res')), (risk, ('cov', 'spec'))):
        for day in days:
            for key in keys:
                require('models', f'tushare_cne5_{key}', int(day))

    label_scope = records('labels', 'scope')
    if adjustment is not None and (not adjustment.get('residual_policy')
                                   or label_scope.get('residual_policy') != {'version': adjustment['residual_policy']}):
        raise ReplayDifference('Adjusted residual label policy differs from admission')
    labels = label_scope['labels']
    if full_cne5:
        from src.res.derived.labels import ClassicLabelsUpdater

        # Require every matured window, even if a missing partition and its receipt
        # were both omitted from the stage plan.
        jobs = ClassicLabelsUpdater.label_jobs()
        if adjustment is not None and set(labels) != {key for _, _, _, key in jobs}:
            raise ReplayDifference('Missing adjusted label families')
        for horizon, lag, price, name in jobs:
            if adjustment is None and (horizon < 5 or price != 'close'):
                continue
            required = [d for d in dates[:-(horizon + int(lag))] if d >= ClassicLabelsUpdater.START_DATE]
            if not required or labels.get(name) != [horizon, lag, required]:
                raise ReplayDifference(f'Incomplete mature residual labels: {name}')
    targets = {f'{key}/{day}' for key, (_, _, days) in labels.items() for day in days}
    completed('labels', 'labels', targets)
    writes = completed('labels', 'label_writes')
    if not targets or not writes <= targets or (full_cne5 and writes != targets):
        raise ReplayDifference('Incomplete residual label scope')
    for item in writes:
        key, day = item.split('/')
        require('labels', key, int(day))

    limits = records('statistics', 'scope')['maturity']
    stats = records('statistics', 'stats-plan')
    carry = plan.get('pending_stats', {})
    values = plan['values']
    history = plan.get('return_stats', {}) if full_cne5 else {}
    if full_cne5:
        from src.ops.maintenance_jobs.financial_returns import EVENT_FACTORS

        weights = records('residuals', 'pooling_weights')
        expected_weights = {n: values[n] for n in EVENT_FACTORS if values.get(n)}
        if weights != expected_weights:
            raise ReplayDifference('Incomplete event factor weight coverage')
        for name in weights:
            require('pooling_weight', name)
    if limits != {'daily': dates[-2], 'weekly': dates[-6]} or stats.keys() != values.keys() | carry.keys() | history.keys():
        raise ReplayDifference('Incomplete statistics scope or maturity')
    batches = set()
    for name, periods in stats.items():
        for period, end in limits.items():
            days = sorted(day for day in set(values.get(name, ())).union(carry.get(name, {}).get(period, ()))
                          if day <= end)
            days = sorted(set(days).union(history.get(name, {}).get(period, ())))
            if periods[period] != days or (days and days[-1] > end):
                raise ReplayDifference(f'Incomplete statistics coverage: {name}/{period}')
            if days:
                require(f'factor_stats_{period}', name)
            for batch in batched(days, 40):
                batches.add(f'{name}/{period}/{batch[0]}-{batch[-1]}')
    completed('statistics', 'stats', batches)


def _verified_roster_additions(root: Path, baseline: Path, db: sqlite3.Connection) -> set[str]:
    """Read both partitions and verify separately journaled all-null listing additions."""
    table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='universe_additions'").fetchone()
    if table is None:
        return set()
    scope = replay._frozen_admission(db)
    verified: set[str] = set()
    for name, day, raw in db.execute('SELECT factor,day,receipt FROM universe_additions'):
        path = DB.DBPath.PathExact('stock_factor', name, day)
        relative = path.relative_to(PATH.data)
        before = real_tree(baseline / 'data' / relative)
        after = real_tree(root / replay._upper_path(path))
        proof = _record(root / f'reviewed-universe-{name}-{day}.json')
        item = f'{name}/{day}'
        if (proof != json.loads(raw) or proof['factor'] != name or proof['day'] != day
                or proof['status'] != 'verified' or proof['total_value_changes'] != 0
                or proof['numerical_digest'] is not None or proof['snapshot'] != scope['source']
                or proof['commit'] != scope['commit'] or proof['policy'] != scope['policy']
                or proof['before_sha256'] != file_sha256(before) or proof['after_sha256'] != file_sha256(after)):
            raise ReplayDifference(f'Roster receipt identity or partition changed: {item}')
        old = Load.pandas(before, missing_ok=False, key_column=None).set_index('secid')[name]
        new = Load.pandas(after, missing_ok=False, key_column=None).set_index('secid')[name]
        added = new.index.difference(old.index)
        members = proof['securities']
        if (not old.index.is_unique or not new.index.is_unique or old.index.hasnans or new.index.hasnans
                or len(old) != proof['before_rows'] or len(new) != proof['after_rows']
                or not len(added) or not old.index.difference(new.index).empty
                or sorted(row['secid'] for row in members) != sorted(added)
                or any(row['value'] is not None or row['first_day_quote'] is not True for row in members)
                or not new.loc[added].isna().all() or not new.reindex(old.index).equals(old)):
            raise ReplayDifference(f'Roster receipt does not match added null rows: {item}')
        verified.add(item)
    return verified


def _check_frozen_dependents(baseline: Path, through: int, panels: dict, blocks: dict, *,
                             adjusted: bool = False, created: dict | None = None) -> None:
    """A lost scope entry and its missing publication must not disappear together."""
    from src.data.util import DataBlock
    from src.ops.maintenance_jobs.ht_scope import HT_END, HT_START
    from src.shared.numeric.ht_master import COLUMNS

    required: set[int] = set()
    if adjusted:
        dates = set(_frozen_dates(baseline, through))
        required = {d for d in dates if HT_START <= d <= HT_END}
        if HT_START not in required or min(through, HT_END) not in required:
            raise ReplayDifference('Incomplete frozen Huatai calendar')
        if created is None or set(created) != set(COLUMNS):
            raise ReplayDifference('Incomplete new Huatai partition inventory')
    for key in COLUMNS:
        folder = real_tree(baseline / 'data' / DB.DBPath.Parent('exposure', key).relative_to(PATH.data))
        suffix = DB.DBPath.PathExact('exposure', key, through).suffix
        stored = {int(d) for year in folder.glob('[0-9][0-9][0-9][0-9]')
                  for d in DB.flat_dates(real_tree(year), prefix=f'{key}.', suffix=suffix, year=int(year.name))
                  if 20100101 <= d <= through}
        if adjusted and created is not None and created[key] != sorted(required - stored):
            raise ReplayDifference(f'Frozen Huatai creation scope changed: {key}')
        if panels.get(key) != sorted(stored | required):
            raise ReplayDifference(f'Frozen CNE5 panel coverage changed: {key}')
    keys = ['y', 'y_lag0', 'y_open', 'y_vwap']
    if adjusted:
        from src.ops.maintenance_jobs.financial_adjustments import PRICE_BLOCKS

        keys.extend((*PRICE_BLOCKS, 'forecast', 'momentum', 'volatility', 'correlation', 'liquidity'))
    for frame in ('fit', 'predict'):
        for key in keys:
            item = f'{frame}/{key}'
            target = DataBlock.path_preprocess(key, frame, find_if_not_exists=False)
            path = baseline / 'interim' / target.relative_to(PATH.interim)
            if key == 'y' or key.startswith('y_'):
                source = DataBlock.find_existing_dump_path(path)
                if not source.exists() and key != 'y':
                    source = DataBlock.find_existing_dump_path(path.with_name(f'X_{key}{path.suffix}'))
            else:
                # Production may have changed from X_trade_day to X_day since the snapshot.
                aliases = [path.with_name(f'X_{alias}{path.suffix}') for alias in DataBlock.data_type_alias(key)]
                source = DataBlock.find_existing_dump_path(next((p for p in aliases if p.exists()), aliases[-1]))
            if not source.exists():
                if item in blocks:
                    raise ReplayDifference(f'Missing frozen label block: {item}')
                continue
            if not blocks.get(item):
                raise ReplayDifference(f'Missing CNE5 label block: {item}')
            if source.suffix == '.mmap':
                index = Load.mmap(real_tree(source), values=False, index=True)['index']
                if blocks[item] != sorted(int(d) for d in index['date'] if d <= through):
                    raise ReplayDifference(f'Incomplete frozen label dates: {item}')


def _check_panel_publications(root: Path, panels: dict[str, list[int]], publications: set[str]) -> None:
    """Reject unplanned files and published dates even when no checkpoint names them."""
    from src.shared.numeric.ht_master import COLUMNS

    if set(panels) != set(COLUMNS):
        raise ReplayDifference('Incomplete Huatai panel keys')
    expected = set()
    actual = set()
    prefixes = []
    for key, days in panels.items():
        folder = replay._upper_path(DB.DBPath.Parent('exposure', key))
        prefixes.append(folder + '/')
        expected.update(replay._upper_path(DB.DBPath.PathExact('exposure', key, d)) for d in days)
        actual.update(real_tree(path).relative_to(root).as_posix()
                      for path in real_tree(root / folder).glob(f'????/{key}.*'))
    roots = tuple(prefixes)
    if actual != expected or {p for p in publications if p.startswith(roots)} != expected:
        raise ReplayDifference('Huatai output files or publication receipts differ from the frozen plan')


def _coverage(root: Path, baseline: Path, through: int, db: sqlite3.Connection) -> dict[str, int]:
    runtime = root / 'runtime' / PATH.lc_machine.name
    ledger = runtime / REVIEWED_REPLAY / 'progress.sqlite'

    def receipt(stage: str, item: str, path: Path = ledger):
        rows = read_rows(path, 'SELECT value FROM checkpoints WHERE stage=? AND item=?', (stage, item), strict=True)
        if len(rows) != 1:
            raise ReplayDifference(f'Missing checkpoint: {stage}/{item}')
        return json.loads(rows[0][0])

    for phase in _STAGES:
        if receipt(f'{REVIEWED_REPLAY}_{phase}/complete', phase) is not True:
            raise ReplayDifference(f'Incomplete stage: {phase}')
    plan = receipt(f'{REVIEWED_REPLAY}_inventory/scope', 'manifest')
    blocks = receipt(f'{REVIEWED_REPLAY}_datablocks/scope', 'blocks')
    if (plan['through'] != through or set(plan['groups']) != set(_PHASES)
            or sorted(n for names in plan['groups'].values() for n in names) != sorted(plan['values'])
            or any(not blocks.get(f'fit/{key}') for key in ('style', 'y', 'y_lag0'))):
        raise ReplayDifference('Incomplete factor inventory or fit blocks')
    publications = {path for path, in db.execute('SELECT path FROM publications')}
    changes = {f'{name}/{day}' for name, day in db.execute('SELECT factor, day FROM value_batches')
               if name in plan['values']}
    roster = _verified_roster_additions(root, baseline, db)
    if roster & changes:
        raise ReplayDifference('Roster receipt overlaps numerical evidence')
    for item in roster:
        name, day = item.split('/')
        if int(day) not in plan['values'].get(name, ()):
            raise ReplayDifference(f'Roster receipt is outside the factor inventory: {item}')
    changes |= roster
    if root.name == replay._ADJUSTED_GENERATION:
        from src.ops.maintenance_jobs.financial_roster import verify

        corrected = verify(root, baseline, db)
        if corrected & roster or any(int(item.split('/')[1]) not in plan['values'].get(item.split('/')[0], ())
                                     for item in corrected):
            raise ReplayDifference('Overlapping or out-of-plan adjusted roster changes')
        changes |= corrected
    counts = {}
    for phase in _PHASES:
        expected = {f'{name}/{day}' for name in plan['groups'][phase] for day in plan['values'][name]}
        prefix = f'{REVIEWED_REPLAY}_{phase}/'
        actual = dict(read_rows(ledger, 'SELECT item,value FROM checkpoints WHERE stage=?',
                                (prefix + 'values',), strict=True))
        if not expected or expected != actual.keys() or set(actual.values()) - {'true', 'false'}:
            raise ReplayDifference(f'Incomplete factor-date coverage: {phase}')
        changed = {item for item, value in actual.items() if value == 'true'}
        writes = read_rows(ledger, 'SELECT item FROM checkpoints WHERE stage=?', (prefix + 'writes',), strict=True)
        if changed != {item for item, in writes} or changed != expected.intersection(changes):
            raise ReplayDifference(f'Factor writes differ from numerical or roster evidence: {phase}')
        for item in changed:
            name, day = item.split('/')
            path = DB.DBPath.PathExact('stock_factor', name, int(day))
            if replay._upper_path(path) not in publications:
                raise ReplayDifference(f'Missing factor publication: {item}')
        counts[phase] = len(expected)
    dates = _frozen_dates(baseline, through)
    scope = replay._frozen_admission(db)
    full_cne5 = 'full_cne5_v1' in scope
    adjustment = scope['returns'] if scope.get('returns', {}).get('adjfactor_mode') == 'reviewed' else None
    if full_cne5:
        from src.data.preprocess.core import PreProcessor
        from src.ops.maintenance_jobs.financial_replay import _RESIDUALS
        from src.ops.maintenance_jobs.financial_returns import EVENT_FACTORS, MARKET_FACTORS, statistics_inventory
        from src.res.factor.defs.stock.level1.behavior import momentum_umr_new
        from src.shared.numeric.return_version import require_current_returns

        market_phases = set(plan['groups']['values'])
        if adjustment and 'bse' in adjustment:
            market_phases.update(plan['groups']['components'])
        if (not {*momentum_umr_new.__all__, *_RESIDUALS, *EVENT_FACTORS} <= set(plan['groups']['residuals'])
                or not set(MARKET_FACTORS) <= market_phases):
            raise ReplayDifference('Missing CNE5 or market return dependencies')
        panels = receipt(f'{REVIEWED_REPLAY}_datablocks/scope', 'ht_panels')
        created = receipt(f'{REVIEWED_REPLAY}_datablocks/scope', 'ht_created') if adjustment is not None else None
        _check_frozen_dependents(baseline, through, panels, blocks, adjusted=adjustment is not None, created=created)
        if created is not None:
            _check_panel_publications(root, panels, publications)
            counts['ht_panels'] = sum(map(len, panels.values()))
            counts['ht_created'] = sum(map(len, created.values()))
        if plan.get('return_stats') != statistics_inventory(baseline):
            raise ReplayDifference('Statistics inventory differs from frozen history')
        if adjustment is not None:
            from src.ops.maintenance_jobs.financial_consensus import verify_plan
            from src.ops.maintenance_jobs.financial_price_dependents import verify_norms

            verify_plan(plan, baseline, dates)
            if 'bse' in adjustment:
                from src.ops.maintenance_jobs import financial_bse_dependents
                from src.ops.maintenance_jobs.financial_replay import _matches_adjusted_inventory

                if not _matches_adjusted_inventory(plan):
                    raise ReplayDifference('Combined factor ownership differs from the reviewed plan')
                financial_bse_dependents.verify_plan(plan, baseline, dates)
            verify_norms(blocks, receipt(f'{REVIEWED_REPLAY}_datablocks/scope', 'price_norms'), publications)
        for name in plan['values'].keys() | plan['return_stats'].keys() | plan.get('pending_stats', {}).keys():
            periods = receipt(f'{REVIEWED_REPLAY}_statistics/stats-plan', name)
            for period, days in periods.items():
                if not days:
                    continue
                path = DB.DBPath.PathExact(f'factor_stats_{period}', name)
                frame_stats = Load.pandas(real_tree(root / replay._upper_path(path)), missing_ok=False, key_column=None)
                require_current_returns(frame_stats, f'{name}/{period}')
                if frame_stats['date'].tolist() != days:
                    raise ReplayDifference(f'Unexpected statistics dates: {name}/{period}')
        for frame in ('fit', 'predict'):
            for key in ('style', 'indus', 'y', 'y_lag0'):
                days = blocks.get(f'{frame}/{key}', [])
                if not days or days != [d for d in dates if days[0] <= d <= days[-1]]:
                    raise ReplayDifference(f'Incomplete CNE5 block scope: {frame}/{key}')
            for key in ('style', 'indus'):
                item = f'{frame}/{key}'
                expected = ([d for d in dates if d >= PreProcessor.fit_start] if frame == 'fit'
                            else dates[PreProcessor.predict_start - 1:])
                if (blocks[item] != expected
                        or receipt(f'{REVIEWED_REPLAY}_datablocks/verified_risk', item) != expected):
                    raise ReplayDifference(f'Unverified CNE5 input block: {item}')
    _downstream(ledger, publications, plan, dates, full_cne5=full_cne5, adjustment=adjustment)
    revision = 'factorseq_stock_daily_v1'
    sequence = runtime / revision / 'progress.sqlite'
    spans = receipt(f'{revision}/verify', 'complete', sequence)
    for key in ('factorseq', 'factorperf'):
        if spans[key].get('fit', 0) < dates[-11] or spans[key]['predict'] < through or spans[key]['overlap'] < 60:
            raise ReplayDifference(f'Incomplete fit/predict sequence: {key}')
    sequence_keys = {f'{frame}/{key}' for frame in ('fit', 'predict') for key in ('factorseq', 'factorperf')}
    for path, prefix, required in ((ledger, f'{REVIEWED_REPLAY}_datablocks', set(blocks)),
                                   (sequence, revision, sequence_keys)):
        for key in required:
            rows = read_rows(path, 'SELECT value FROM checkpoints WHERE stage=? AND item IN (?,?)',
                             (f'{prefix}/{prefix}_block', key, f'{key}/masked'), strict=True)
            if len(rows) != 1 or replay._upper_path(Path(json.loads(rows[0][0])['path'])) not in publications:
                raise ReplayDifference(f'Missing block publication: {key}')
    return counts


def _candidates(root: Path, db: sqlite3.Connection) -> tuple[int, bytes]:
    records = bytearray()
    count = 0
    for path, raw, pending in db.execute('SELECT path,receipt,pending FROM publications ORDER BY path'):
        relative = Path(path)
        if (pending is not None or not raw or not json.loads(raw) or len(relative.parts) < 2
                or relative.parts[0] not in {f'{name}-upper' for name in replay._LAYERS}
                or path != relative.as_posix() or '..' in relative.parts
                or (root / relative).resolve() != root.resolve() / relative):
            raise ReplayDifference(f'Invalid or pending publication: {path}')
        # Quote shadows are inputs, never candidates for replacing vendor data.
        if any(relative.is_relative_to(replay._upper_path(DB.DBPath.Parent('trade', key)))
               for key in ('day', 'day_val', 'day_limit')):
            continue
        records.extend((json.dumps(dict(path=path, receipt=json.loads(raw)), sort_keys=True) + '\n').encode())
        count += 1
    if not count:
        raise ReplayDifference('No publication receipts')
    replay._verify_publications(root, db)
    return count, bytes(records)


def _verify(root: Path, baseline: Path, export: str | None) -> dict:
    admission = root / 'admission.sqlite'
    if admission.is_symlink() or not admission.is_file():
        raise ReplayDifference('Missing or linked admission database')
    with closing(sqlite3.connect(admission.as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        scope = _identity(root, baseline, db)
        coverage = _coverage(root, baseline, scope['through'], db)
        review = verify_review(root, db)
        if review['pending'] or review != _record(root / 'value-review.json'):
            raise ReplayDifference('Pending or inconsistent numerical review')
        count, manifest = _candidates(root, db)
    summary = dict(status='verified', full_cne5='full_cne5_v1' in scope, scope=review['scope'], commit=scope['commit'], snapshot=scope['source'],
                   through=scope['through'], publications=count, publications_sha256=sha256(manifest).hexdigest(),
                   batches=review['batches'], rows=review['rows'], factor_dates={k: coverage[k] for k in _PHASES},
                   cutover_authorized=False)
    if 'ht_panels' in coverage:
        summary['ht_panel_dates'] = dict(total=coverage['ht_panels'], created=coverage['ht_created'],
                                         replaced=coverage['ht_panels'] - coverage['ht_created'])
    chain = None
    if 'returns' in scope:
        returns = scope['returns']
        summary['returns'] = {k: v for k, v in returns.items() if k not in ('delta', 'targets')}
        if 'sources' in returns:
            from src.ops.maintenance_jobs.financial_price_sources import source_chain

            chain = source_chain(root, baseline, returns)
            summary['price_sources_sha256'] = sha256(chain).hexdigest()
        if 'delta' in returns:
            summary['adjusted_rows'] = sum(map(len, returns['delta'].values()))
            summary['adjusted_dates'] = {k: len(v) for k, v in returns['targets'].items() if v}
    if export is not None:
        target = acceptance_batch(export, create=True)
        if chain is not None:
            atomic_bytes(target / 'price-sources.jsonl', chain, replace=False)
        atomic_bytes(target / 'publications.jsonl', manifest, replace=False)
        atomic_bytes(target / 'summary.json', json.dumps(summary, indent=2).encode(), replace=False)
        Logger.stdout(f'Candidate inventory: {target}')
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adjusted', action='store_true')
    parser.add_argument('--export', help='New batch name under results/custom/financial_pit_review/v4_acceptance')
    args = parser.parse_args()
    generation = replay._ADJUSTED_GENERATION if args.adjusted else 'v4'
    root = PATH.lc_machine / 'financial_version_replays' / generation
    baseline = PATH.lc_machine / 'financial_version_snapshots' / generation
    try:
        if not root.is_dir() or root.is_symlink():
            raise ReplayDifference(f'Missing or linked {generation} generation: {root}')
        blocked = [name for name in (VALUES_HOLD, 'paused.json', 'stop', 'failure-sample.json') if (root / name).exists()]
        if blocked or not (root / 'computed.json').is_file():
            for name, keys in [('progress.json', ('stage', 'status', 'work_progress')),
                               ('value-review.json', ('batches', 'rows', 'pending'))]:
                if (root / name).is_file():
                    record = _record(root / name)
                    if 'pending' in record:
                        record['pending'] = len(record['pending'])
                    Logger.stdout(json.dumps({key: record.get(key) for key in keys}))
            if blocked:
                raise ReplayDifference(f'Resolve {blocked} before acceptance')
            Logger.stdout(f'Incomplete {generation} generation. No cutover or archive authorized.')
            return 2
        with portalocker.Lock(root.parent / 'reviewed-replay.lock', mode='rb', timeout=0,
                              flags=portalocker.LOCK_SH | portalocker.LOCK_NB):
            for name in (VALUES_HOLD, 'paused.json', 'stop', 'failure-sample.json', 'mmap-publication.json'):
                if (root / name).exists():
                    raise ReplayDifference(f'Resolve {name} before acceptance')
            summary = _verify(root, baseline, args.export)
        Logger.stdout(json.dumps(summary))
        return 0
    except (ReplayDifference, OSError, sqlite3.Error, TypeError, ValueError, KeyError, AttributeError,
            subprocess.SubprocessError, portalocker.LockException) as exc:
        Logger.stdout(f'Blocked {generation} acceptance: {exc}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
