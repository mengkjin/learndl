"""Reproduce dated withdrawal counts and the retired 302132 shadow on the archived book."""
from __future__ import annotations

from unittest.mock import Mock, patch

import pandas as pd

from src.data.loader import financial_versions
from src.data.util.prices.supplement import AdjfactorBook
from src.ops import financial_replay_acceptance as audit, financial_version_replay as launcher
from src.ops.maintenance_jobs import financial_adjustments as adj
from src.ops.maintenance_jobs.adjfactor_handoff import after_values
from src.proj import DB, PATH
from tests.automation.test_financial_adjustments import AdjustmentFixture

__all__ = ['ArchivedAdjustmentTest']


class ArchivedAdjustmentTest(AdjustmentFixture):
    def setUp(self):
        super().setUp()
        self.book = AdjfactorBook(PATH.resource / 'default_data/audit/adjfactor/20270102/records.json')
        self.policy = dict(through=20261231, review_asof=20270101, adjfactor_mode='reviewed',
                           supplement_sha256=self.book.digest, numeric_review='before_acceptance')

    def test_dated_evidence(self):
        dates = sorted({*self.book.dates(asof=20270102), 20261231})
        scope = adj.review_scope(self.policy, self.book, self.original, dates)
        self.assertEqual(sum(map(len, scope['delta'].values())), 173)
        self.assertEqual(scope['visible_days'], 19)
        with patch.object(adj, 'datetime') as clock:
            clock.now.return_value.strftime.return_value = '20270102'
            second = adj.review_scope({**self.policy, 'review_asof': 20270102}, self.book, self.original, dates)
        self.assertEqual(second['visible_days'], 353)
        self.assertEqual(sum(map(len, second['delta'].values())), 507)
        self.assertNotEqual(scope['plan'], second['plan'])
        with self.assertRaisesRegex(ValueError, 'control outside'):
            adj.review_scope({**self.policy, 'through': 20250217}, self.book, self.original, [20250217])
        for change in [dict(review_asof=20261231), dict(review_asof=20990101),
                       dict(supplement_sha256='changed'), dict(adjfactor_mode='frozen_raw')]:
            with self.assertRaises(ValueError):
                adj.review_scope({**self.policy, **change}, self.book, self.original, dates)

    def test_real_shadow_halt_chain_resume_and_no_vendor_candidate(self):
        day, following = self.days[:2]
        def quote(code, factor, close, preclose):
            return pd.DataFrame(dict(secid=[code], adjfactor=[factor], close=[close], preclose=[preclose],
                                     status=[1.], high=[close], low=[close], open=[close], vwap=[close]))
        first = quote(302132, 1., 68.01, 72.18)
        for date, raw in [(20250214, quote(300114, 5.976, 72.18, 72.30)), (day, first),
                          (20250224, quote(302132, 5.976, 64.80, 65.8))]:
            path = adj._source(self.original, 'trade', 'day', date)
            path.parent.mkdir(parents=True, exist_ok=True)
            raw.to_feather(path)
        frozen = adj._source(self.original, 'trade', 'day', day)
        before = frozen.read_bytes()
        for key, date, raw in [('day', day, first), ('day', following, quote(2, 1., 10., 10.)),
                               ('adjprice', 20250214, quote(300114, 1., 10., 10.))]:
            path = DB.DBPath.PathExact('trade', key, date)
            self.assertTrue(path.is_relative_to(self.root))
            path.parent.mkdir(parents=True, exist_ok=True)
            raw.to_feather(path)
        targets = {'trade/day': [day], 'trade/adjprice': [day, following], 'information/list_day_price': [],
                   'trade/5day': [], 'trade/10day': [], 'trade/20day': [], 'exposure/alpha158': []}
        scope = dict(supplement=self.book.digest, review_asof=20270101, plan='test',
                     delta={str(day): [302132]}, targets=targets)
        step = adj.make_step(self.original, scope)
        self.ledger('values').mark('complete', 'values')
        def stage(name, run):
            if not run(self.ledger(name)):
                return False
            self.ledger(name).mark('complete', name)
            return True
        listing = pd.DataFrame(dict(secid=[302132], adj_list_price=[20.]))
        with (patch.object(financial_versions, 'active_financial_versions', return_value=Mock()),
              patch.object(adj, 'AdjfactorBook', return_value=self.book),
              patch('src.ops.maintenance_jobs.adjfactor_handoff.AdjfactorBook', return_value=self.book),
              patch.object(AdjfactorBook, 'dates', return_value=(day,)),
              patch.object(adj, 'build_listing_prices', side_effect=[InterruptedError, listing]),
              patch('src.data.util.prices.adjusted.listing_description',
                    return_value=pd.DataFrame(columns=['secid', 'list_dt', 'delist_dt']))):
            with self.assertRaises(InterruptedError):
                after_values(step, following, self.ledger, stage)
            self.assertEqual(DB.load('trade', 'day', day).adjfactor.item(), 5.976)
            self.assertTrue(after_values(step, following, self.ledger, stage))
            self.assertTrue(after_values(step, following, self.ledger, stage))
        self.assertEqual(frozen.read_bytes(), before)
        for date in (day, following):
            prices = DB.load('trade', 'adjprice', date).set_index('secid')
            self.assertAlmostEqual(prices['close'].to_dict()[302132], 68.01 * 5.976)
        count, manifest = audit._candidates(self.root, self.db)
        self.assertEqual(count, 3)
        self.assertNotIn(b'/day/', manifest)
        self.assertEqual(self.ledger('adjfactor').receipts('quote_delta'), scope['delta'])
        DB.DBPath.PathExact('trade', 'day', day).write_bytes(before)
        with self.assertRaisesRegex(launcher.ReplayDifference, 'publication changed'):
            audit._candidates(self.root, self.db)
        first.assign(close=99.).to_feather(frozen)
        with self.assertRaisesRegex(ValueError, 'source_changed'):
            adj.reviewed_quotes(self.book, self.original, scope, day)
