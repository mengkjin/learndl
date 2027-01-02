"""The optional v4 extension stays inert and cannot overtake financial values."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from src.data.util.prices.supplement import ReviewResult
from src.ops.maintenance_jobs import adjfactor_handoff as handoff, financial_replay as replay
from src.ops.nightly_factor_repair import Repair

__all__ = ['HandoffTest']


class HandoffTest(TestCase):
    def setUp(self):
        self.db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.guard = Mock()
        self.consume = Mock(return_value=True)
        self.step = handoff.AdjfactorStep('book', 'scope', self.consume)
        self.book = self.enterContext(patch.object(handoff, 'AdjfactorBook')).return_value
        self.book.digest = 'book'
        self.book.dates.return_value = [20250217]
        self.book.read.return_value = ReviewResult(pd.DataFrame(), (302132,), {})

    def ledger(self, name):
        return Repair(self.db, self.guard, 0, revision=name, scoped=True)

    def stage(self, name, execute):
        ledger = self.ledger(name)
        if not execute(ledger):
            return False
        ledger.mark('complete', name)
        return True

    def execute(self):
        return handoff.after_values(self.step, 20261231, self.ledger, self.stage)

    def test_default_off_no_ledger_or_quote_access(self):
        ledger = Mock()
        self.assertTrue(handoff.after_values(None, 20261231, ledger, self.stage))
        ledger.assert_not_called()
        self.book.read.assert_not_called()

    def test_guard_and_resume(self):
        with self.assertRaisesRegex(ValueError, 'not completed'):
            self.execute()
        self.ledger('values').mark('complete', 'values')
        self.consume.side_effect = [False, True]
        self.assertFalse(self.execute())
        self.assertTrue(self.execute())
        self.assertTrue(self.execute())
        self.book.read.assert_called_once_with(20250217, asof=20261231)
        self.assertEqual(self.consume.call_count, 2)
        self.assertEqual(self.consume.call_args.args[2], {20250217: (302132,)})
        self.book.digest = 'changed'
        with self.assertRaisesRegex(ValueError, 'snapshot'):
            self.execute()

    def test_no_retroactive_insertion(self):
        for phase in ('values', 'components'):
            self.ledger(phase).mark('complete', phase)
        with self.assertRaisesRegex(ValueError, 'downstream'):
            self.execute()

    def test_explicit_restatement_pins_review_and_keeps_sample_end(self):
        self.ledger('values').mark('complete', 'values')
        self.step = handoff.AdjfactorStep('book', 'scope', self.consume, review_asof=20270101)
        self.book.dates.return_value = [20250217, 20270101]
        self.assertTrue(self.execute())
        self.book.read.assert_called_once_with(20250217, asof=20270101)
        self.step = handoff.AdjfactorStep('book', 'scope', self.consume)
        with self.assertRaisesRegex(ValueError, 'Changed adjfactor scope'):
            self.execute()

    def test_partial_component_work_blocks_insertion(self):
        self.ledger('values').mark('complete', 'values')
        self.ledger('components').mark('writes', 'sample/20250217')
        with self.assertRaisesRegex(ValueError, 'downstream'):
            self.execute()
        self.consume.assert_not_called()

    def test_cannot_skip_step_when_resuming_an_admitted_run(self):
        self.ledger(f'{replay.REVIEWED_REPLAY}_adjfactor').mark('scope', 'inputs', {'plan': 'scope'})
        with self.assertRaisesRegex(ValueError, 'Cannot drop'):
            replay._execute(self.db, self.guard, 0, replay.REVIEWED_REPLAY)

    def test_reviewed_only_after_values_before_components(self):
        # Stop at the handoff. No factor calculator or real downstream is run.
        groups = replay._inventory_groups(reviewed=True, adjusted=True)
        self.ledger('inventory').mark('scope', 'manifest', dict(
            groups=groups, values={name: [] for group in groups.values() for name in group},
            through=20261231, gaps={}))
        order = []

        def stage(name, action):
            order.append(name)
            return True

        with (patch('src.ops.maintenance_jobs.financial_bse.prepare',
                    side_effect=lambda *_: order.append('bse')) as baseline,
              patch.object(replay.FactorCalculator, 'get'),
              patch.object(replay.DataBlock, 'path_preprocess') as path,
              patch.object(replay.DataBlock, 'preprocess_dates', return_value=[20250217]),
              patch.object(replay.ClassicLabelsUpdater, 'LABEL_TYPES', ()),
              patch.object(handoff, 'after_values', return_value=False) as hook):
            path.return_value.exists.return_value = True
            state, _ = replay._full_outputs(self.guard, stage, self.ledger, reviewed=True, adjfactor=self.step)
        self.assertEqual(state, 'waiting on data')
        self.assertEqual(order, ['bse', 'inventory', 'values'])
        baseline.assert_called_once_with(self.ledger, stage, self.step.plan_digest)
        hook.assert_called_once()
