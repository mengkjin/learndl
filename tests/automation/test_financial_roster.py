"""Isolate paired roster and numerical reviews from the production ledger and legacy replay."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.ops import financial_replay_review as review, financial_version_replay as replay
from src.ops.maintenance_jobs import financial_roster as roster
from src.ops.maintenance_jobs.financial_indicators import _repair
from src.proj import DB, PATH, Save

__all__ = []


class RosterTest(unittest.TestCase):
    name = 'etop_est'
    day = 20241231
    item = f'{name}/{day}'

    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = folder / replay._ADJUSTED_GENERATION
        self.base = folder / 'baseline'
        self.root.mkdir()
        self.base.mkdir()
        self.enterContext(patch.dict('os.environ', {replay.REPLAY_GENERATION_ENV: str(self.root)}))
        self.enterContext(patch.object(replay, '_MOUNTED_ROOT', str(self.root)))
        self.enterContext(patch.object(replay, '_ADJUSTED_BASE', self.base))
        self.enterContext(patch.object(replay._IsolatedCheckpoint, '__call__'))
        rule = dict(missing=[1391], extra=[2111], evidence='synthetic grid explanation')
        self.policy = dict(differences={}, numeric_review='before_acceptance', adjfactor_mode='reviewed',
                           consensus_roster={self.item: rule})
        raw = json.dumps(self.policy).encode()
        (self.root / 'comparison.json').write_bytes(raw)
        self.scope = dict(policy=sha256(raw).hexdigest(), commit='candidate', analyst_reports='frozen',
                          returns=dict(adjfactor_mode='reviewed'))
        self.db = self.enterContext(replay._open_admission(self.root, self.scope))
        self.guard = replay._IsolatedCheckpoint(self.root, self.db)
        review.begin_review(self.guard)
        self.old = pd.Series([1., 4., None, 0.], index=[1, 2111, 3, 4])
        self.new = pd.Series([2., 0., None, -1.], index=[1, 4, 1391, 3])

    def record(self):
        return roster.record(self.guard, self.name, self.day, self.old, self.new)

    def publish(self):
        path = DB.DBPath.PathExact('stock_factor', self.name, self.day)
        for frame, target in ((self.old, self.base / 'data' / path.relative_to(PATH.data)),
                              (self.new, self.root / replay._upper_path(path))):
            target.parent.mkdir(exist_ok=True, parents=True)
            Save.df(frame.rename_axis('secid').rename(self.name).reset_index(), target)

    def test_scope_is_exact_and_requires_human_evidence(self):
        observed = {self.item: ([1391], [2111])}
        roster.check_scope(self.policy, observed)
        for invalid in ({}, {self.item: ([1391], [])}, {self.item: ([2111], [1391])}):
            with self.assertRaises(replay.ReplayDifference):
                roster.check_scope(self.policy, invalid)
        draft = {**self.policy, 'consensus_roster': {self.item: dict(missing=[1391], extra=[2111], evidence=' ')}}
        with self.assertRaises(replay.ReplayDifference):
            roster.check_scope(draft, observed)

    def test_repeat_and_scope_guards(self):
        self.assertFalse(roster.record(object(), self.name, self.day, self.old, self.new))
        with patch.object(replay, '_MOUNTED_ROOT', 'legacy'):
            self.assertFalse(self.record())
        self.assertFalse(roster.record(self.guard, 'price_potential', self.day, self.old, self.new))
        self.assertTrue(self.record())
        self.assertTrue(self.record())
        self.assertFalse(roster.record(self.guard, self.name, self.day, self.new, self.new))
        self.assertEqual(self.db.execute('SELECT count(*) FROM consensus_roster').fetchone(), (1,))
        self.assertEqual(self.db.execute('SELECT secid,old_value,new_value FROM value_changes ORDER BY secid').fetchall(),
                         [(1, 1., 2.), (3, None, -1.)])
        for key in (1391, 1):
            bad = self.new.copy()
            bad.at[key] = 19.
            with self.assertRaisesRegex(replay.ReplayDifference, 'retry'):
                roster.record(self.guard, self.name, self.day, self.old, bad)

    def test_approved_roster_cannot_replace_numerical_review(self):
        self.new.at[1391] = -2.
        self.record()
        self.publish()
        with self.assertRaises(review.ReviewPending):
            roster.require(self.guard)
        summary = json.loads((self.root / 'roster-review.json').read_text())
        proof = summary['pending'][self.item]
        self.assertEqual(proof['removed'], [[2111, 4.]])
        self.assertEqual(proof['added'], [[1391, -2.]])
        approval = dict(scope=summary['scope'], decisions={self.item: dict(
            digest=proof['digest'], accept=True, evidence='independent synthetic result')})
        (self.root / 'roster-approvals.json').write_text(json.dumps(approval))
        roster.require(self.guard)
        self.assertEqual(roster.verify(self.root, self.base, self.db), {self.item})
        with self.assertRaises(review.ReviewPending):
            review.require_review(self.guard)
        approval['decisions'][self.item]['digest'] = proof['numerical_digest']
        (self.root / 'value-approvals.json').write_text(json.dumps(approval))
        review.require_review(self.guard)
        self.new.at[4] = 9.
        self.publish()
        with self.assertRaisesRegex(replay.ReplayDifference, 'evidence changed'):
            roster.verify(self.root, self.base, self.db)

    def test_grid_only_and_tampered_decisions(self):
        self.new.at[1] = 1.
        self.new.at[3] = None
        self.record()
        self.publish()
        self.assertEqual(self.db.execute('SELECT count(*) FROM value_batches').fetchone(), (0,))
        with self.assertRaises(review.ReviewPending):
            roster.verify(self.root, self.base, self.db)
        self.assertFalse((self.root / 'roster-review.json').exists())
        with self.assertRaises(review.ReviewPending):
            roster.require(self.guard)
        payload = json.loads((self.root / 'roster-review.json').read_text())
        batch = payload['pending'][self.item]
        self.assertEqual(batch['added'], [[1391, None]])
        self.assertIsNone(batch['numerical_digest'])
        for digest, accepted, evidence in [('bad', True, 'ok'), (batch['digest'], False, 'ok'),
                                           (batch['digest'], True, ' ')]:
            decision = dict(digest=digest, accept=accepted, evidence=evidence)
            (self.root / 'roster-approvals.json').write_text(json.dumps(
                dict(scope=payload['scope'], decisions={self.item: decision})))
            with self.assertRaisesRegex(replay.ReplayDifference, 'Invalid consensus roster approval'):
                roster.verify(self.root, self.base, self.db)

    def test_repair_publishes_complete_new_grid_before_independent_decisions(self):
        path = DB.DBPath.PathExact('stock_factor', self.name, self.day)
        original = self.base / 'data' / path.relative_to(PATH.data)
        candidate = self.root / replay._upper_path(path)
        original.parent.mkdir(exist_ok=True, parents=True)
        candidate.parent.mkdir(exist_ok=True, parents=True)
        old = self.old.rename_axis('secid').rename(self.name).reset_index()
        current = self.new.rename_axis('secid').rename(self.name).reset_index()
        Save.df(old, original)
        ledger = Mock(guard=self.guard)
        ledger.publish.side_effect = lambda frame, *args, **kwargs: Save.df(frame, candidate)
        factor = Mock(factor_name=self.name, db_key=self.name, db_src='stock_factor')
        factor.target_path.return_value = original
        factor.load_factor.return_value = old
        _repair(ledger, factor, self.day, None, reconcile_listings=True, calculated=current)
        ledger.publish.assert_called_once_with(current, 'stock_factor', self.name, self.day, guard=False)
        ledger.mark.assert_called_with('values', self.item, True)
        with self.assertRaises(review.ReviewPending):
            review.require_review(self.guard)
        for layer in ('roster', 'value'):
            report = json.loads((self.root / f'{layer}-review.json').read_bytes())
            digest = report['pending'][self.item]['digest']
            decision = dict(digest=digest, accept=True, evidence=f'synthetic {layer} decision')
            (self.root / f'{layer}-approvals.json').write_text(json.dumps(
                dict(scope=report['scope'], decisions={self.item: decision})))
            if layer == 'roster':
                with self.assertRaises(review.ReviewPending):
                    review.require_review(self.guard)
        review.require_review(self.guard)
        self.assertEqual(roster.verify(self.root, self.base, self.db), {self.item})
