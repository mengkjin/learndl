"""Test manual price decisions, source chains and resumable history handoff in temporary roots."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import ZipFile

import pandas as pd

from src.data.util.prices.supplement import AdjfactorBook
from src.ops.maintenance_jobs import financial_adjustments as adj, financial_price_history as hp
from src.ops.maintenance_jobs.adjfactor_handoff import AdjfactorStep, after_values
from src.ops.maintenance_jobs.financial_price_sources import _relative, compare_sources, source_chain
from src.ops.nightly_factor_repair import Repair

__all__ = []


class HistoryTest(TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory())).resolve()
        p = self.base / 'first240.zip'
        with ZipFile(p, 'w') as bundle:
            bundle.writestr('day.csv', 'day,sid,raw,adjfactor,fresh\n20250217,302132,302132,1,5.976\n')
            bundle.writestr('meta.json', '{"prices":[20250217,20250218]}')
        self.enterContext(patch.object(hp, 'FIRST_PUBLICATION', sha256(p.read_bytes()).hexdigest()))
        self.enterContext(patch.object(hp, 'published_followup', return_value=hp.published_followup().iloc[:0]))
        self.history = hp.PriceHistory(AdjfactorBook(), p, 20270103, 20261231)
        def quote(code, price, prior):
            return pd.DataFrame({'secid': [code], 'close': [price], 'preclose': [prior],
                                 'status': [1.], 'adjfactor': [5.976]})
        self.inputs = {20250214: quote(300114, 72.18, 72.30), 20250217: quote(302132, 68.01, 72.18),
                       20250224: quote(302132, 64.80, 65.8)}

    def test_reject_reintroduced_overlap_and_archive_drift(self):
        archive = self.base / 'first240.zip'
        with self.assertRaisesRegex(ValueError, 'predates'):
            hp.PriceHistory(AdjfactorBook(), archive, hp.FOLLOWUP_ASOF - 1, 20261231)
        with patch.object(hp, 'published_followup', return_value=pd.DataFrame(
                dict(day=[20251031], sid=[920305], raw=[920305], fresh=[3.2584], carry=False))):
            with self.assertRaisesRegex(ValueError, 'Cannot override published'):
                hp.PriceHistory(AdjfactorBook(), archive, 20270103, 20261231)
        archive.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            hp.history_sources(archive)

    def test_verify_fresh_publication_and_physical_id(self):
        h = self.history
        h.verify_published(self.inputs.__getitem__, Mock())
        self.assertNotIn(302132, h.delta.get('20250217', []))
        self.assertIn(20250218, h.affected)
        self.assertIn(600018, h.delta['20030410'])
        self.assertNotIn('20050822', h.delta)
        self.assertIn(20050727, h.affected)
        self.assertNotIn(600018, h.delta.get('20050727', []))
        self.assertEqual(sum(600018 in ids for ids in h.delta.values()), 1)
        self.assertEqual(h.delta, {'20030410': [600018], '20251031': [920305]})
        self.inputs[20250217].at[0, 'adjfactor'] = 1.
        with self.assertRaisesRegex(ValueError, 'Published price'):
            h.verify_published(self.inputs.__getitem__, Mock())
        self.inputs[20250217].at[0, 'adjfactor'] = 5.976
        self.inputs[20250217].at[0, 'secid'] = 300114
        with self.assertRaisesRegex(ValueError, 'Published price'):
            h.verify_published(self.inputs.__getitem__, Mock())

    def test_first_window_never_creates_pre_2005_bars(self):
        dates = [19970102, 20041231, 20050104, 20050105]
        result = adj._targets(self.base, dates, {19970102, 20041231})
        self.assertEqual(result['trade/adjprice'], dates)
        self.assertEqual(result['trade/5day'], dates[-2:])
        self.assertNotIn(19970102, result['trade/20day'])

    def test_only_uncovered_nulls_extend_invalidation(self):
        with patch.object(adj, '_original', side_effect=[pd.DataFrame({'adjfactor': [1.]}),
                                                         pd.DataFrame({'adjfactor': [None]}), pd.DataFrame()]) as read:
            self.assertEqual(adj._carry_dates(self.base, [20261228, 20261229, 20261230], {20261228}), {20261230})
            self.assertEqual(read.call_count, 2)
            with self.assertRaisesRegex(ValueError, 'Missing factor source'):
                adj._carry_dates(self.base, [20261231], set())

    def test_holding_window_is_explicit_and_bound_to_adjustment_plan(self):
        self.enterContext(patch.object(hp, 'published_followup', return_value=pd.DataFrame(
            dict(day=[20211115, 20211116], sid=[545, 545], raw=[545, 545], fresh=[4.5595, 4.5595], carry=False))))
        history = hp.PriceHistory(self.history.main, self.base / 'first240.zip', 20270103, 20261231)
        self.assertNotIn('equity', self.history.sources)
        self.assertIn('followup', history.sources)
        self.assertEqual(history.sources, hp.history_sources(self.base / 'first240.zip', asof=history.asof))
        self.assertEqual(history.delta, {'20030410': [600018], '20251031': [920305]})
        self.assertIn(545, history.published[20211115].index)
        days = sorted(history.affected | {19970102, history.through})
        policy = dict(through=history.through, review_asof=history.asof, adjfactor_mode='reviewed',
                      supplement_sha256=history.main.digest, numeric_review='before_acceptance',
                      price_history=history.sources)
        desc = pd.DataFrame(dict(secid=[600018, 600018], list_dt=[20000719, 20061026],
                                 delist_dt=[20061020, 99991231]))
        self.enterContext(patch.object(adj.Load, 'pandas', return_value=desc))
        self.enterContext(patch.object(history.closed, 'in_window', return_value=False))
        self.enterContext(patch.object(adj, '_carry_dates', return_value={history.through}))
        with patch.object(adj, 'datetime') as clock, patch.object(adj, '_targets', side_effect=lambda *_: {}):
            clock.now.return_value.strftime.return_value = '20270103'
            with self.assertRaisesRegex(ValueError, 'predates'):
                with patch.object(history.closed, 'latest_review', 20270104):
                    adj.review_scope(policy, history.main, self.base, days, history)
            with self.assertRaisesRegex(ValueError, 'calendar'):
                adj.review_scope(policy, history.main, self.base, days[1:], history)
            with self.assertRaisesRegex(ValueError, 'ResidualPolicy'):
                adj.review_scope(policy, history.main, self.base, days, history)
            policy['residual_policy'] = 'inclusive_v0'
            with self.assertRaisesRegex(ValueError, 'holding policy'):
                adj.review_scope(policy, history.main, self.base, days, history)
            policy['residual_policy'] = 'holding_complete_v1'
            with (patch.object(adj.financial_bse, 'freeze', return_value={'dates': [20211115, 20211116]}),
                  patch.object(adj.financial_bse_dependents, 'risk_targets', return_value={}),
                  patch.object(adj.financial_bse_dependents, 'risk_inputs', side_effect=[{}, {'file': 'changed'}])):
                first = adj.review_scope(policy, history.main, self.base, days, history)
                self.assertIn(history.through, first['invalidated'])
                self.assertEqual(first['targets']['trade/adjprice'], days)
                self.assertEqual(first['targets']['trade/day'], [20030410, 20251031])
                self.assertEqual(len(first['carry_anchors']), 799)
                self.assertEqual(first['carry_anchors']['20050727'], 20030410)
                self.assertEqual(first['carry_anchors']['20050822'], 20030410)
                self.assertEqual(first['carry_anchors']['20060925'], 20030410)
                self.assertNotIn(history.through, first['targets']['trade/day'])
                version = adj.make_step(self.base, first, history).residual_policy
                self.assertEqual(version, adj.ResidualPolicy.HOLDING)
                second = adj.review_scope(policy, history.main, self.base, days, history)
                self.assertNotEqual(first['plan'], second['plan'])

    def test_history_handoff_retries_exact_net_keys(self):
        db = self.enterContext(closing(sqlite3.connect(':memory:')))
        def ledger(name):
            return Repair(db, Mock(), 0, revision=name, scoped=True)
        ledger('values').mark('complete', 'values')
        consume = Mock(side_effect=[False, True])
        step = AdjfactorStep(self.history.main.digest, 'plan', consume, 20270103,
                             reviewed_delta=self.history.delta)
        def stage(name, callback):
            return callback(ledger(name))
        self.assertFalse(after_values(step, 20261231, ledger, stage))
        self.assertTrue(after_values(step, 20261231, ledger, stage))
        self.assertEqual(consume.call_args.args[2], {20030410: (600018,), 20251031: (920305,)})
        ledger('adjfactor').mark('quote_delta', '20251031', [545])
        with self.assertRaisesRegex(ValueError, 'Changed reviewed'):
            after_values(step, 20261231, ledger, stage)

    def test_source_chain_separates_shadow_drift_and_day_after(self):
        baseline = self.base / 'baseline'
        original = baseline / 'data'
        live = self.base / 'live'
        upper = self.base / 'data-upper'
        days = [19970102, 19970103]
        for folder in (live, original, upper):
            for path in [_relative('information', 'description'), _relative('information', 'list_day_price'),
                         *(_relative('trade', key, day) for day in days for key in ('day', 'adjprice'))]:
                file = folder / path
                file.parent.mkdir(exist_ok=True, parents=True)
                file.write_bytes(path.name.encode())
        changed = _relative('trade', 'day', days[0])
        (upper / changed).write_bytes(b'effective')
        chain = source_chain(self.base, baseline, {'targets': {'trade/adjprice': days, 'trade/day': days[:1]}})
        first, following = map(json.loads, chain.splitlines())
        self.assertEqual(first['output'], following['previous'])
        signature = sha256(chain).hexdigest()
        self.assertEqual(compare_sources(chain, signature, live)[0], {'same_input': 1, 'requires_effective_reader': 1})
        carried = source_chain(self.base, baseline, {'targets': {'trade/adjprice': days, 'trade/day': days[:1]},
                                                    'carry_anchors': {str(days[1]): days[0]}})
        digest = sha256(carried).hexdigest()
        self.assertEqual(compare_sources(carried, digest, live)[0], {'requires_effective_reader': 2})
        (live / changed).write_bytes(b'new producer')
        self.assertEqual(compare_sources(carried, digest, live)[0], {'review_source_drift': 2})
        self.assertEqual(compare_sources(chain, signature, live)[0]['review_source_drift'], 1)
        with self.assertRaisesRegex(ValueError, 'Invalid'):
            compare_sources(chain, signature + 'x', live)
