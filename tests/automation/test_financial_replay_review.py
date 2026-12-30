"""Verify durable v4 differences, strict input barriers and the end-of-computation review gate."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.ops import financial_replay_review as review, financial_version_replay as replay
from src.ops.maintenance_jobs import factor_sequence

__all__ = []


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict('os.environ', {replay.REPLAY_GENERATION_ENV: str(self.root)}))
        self.enterContext(patch.object(replay._IsolatedCheckpoint, '__call__'))
        policy = dict(differences={}, numeric_review='before_acceptance')
        raw = json.dumps(policy).encode()
        (self.root / 'comparison.json').write_bytes(raw)
        self.scope = dict(policy=sha256(raw).hexdigest(), commit='frozen')
        self.db = self.enterContext(replay._open_admission(self.root, self.scope))
        self.guard = replay._IsolatedCheckpoint(self.root, self.db)
        review.begin_review(self.guard)
        self.old = pd.Series([None, 2., 3., None], index=[45, 718, 2196, 500])
        self.new = pd.Series([28.401, None, 4., None], index=self.old.index)

    def record(self):
        review.compare_values(self.guard, 'epg_est', 20230119, self.old, self.new.iloc[::-1])

    def test_evidence_before_publication_and_retry(self):
        self.record()
        self.record()
        review.compare_values(self.guard, 'epg_est', 20230119, self.new, self.new)
        with replay._open_admission(self.root, self.scope) as db:
            guard = replay._IsolatedCheckpoint(self.root, db)
            review.begin_review(guard)
            self.assertEqual(db.execute('SELECT secid,old_value,new_value FROM value_changes ORDER BY secid').fetchall(),
                             [(45, None, 28.401), (718, 2., None), (2196, 3., 4.)])
            with self.assertRaisesRegex(replay.ReplayDifference, 'retry'):
                review.compare_values(guard, 'epg_est', 20230119, self.old, self.new + 1)

    def test_exact_approvals_after_downstream(self):
        self.record()
        with patch.object(factor_sequence, '_run', return_value=('complete', 'all outputs')) as build:
            with self.assertRaisesRegex(replay.ReplayDifference, 'pending'):
                factor_sequence.build(self.guard, 0, allow_repair=False)
            build.assert_called_once()
            manifest = json.loads((self.root / 'value-review.json').read_bytes())
            self.assertEqual(manifest['rows'], 3)
            item = 'epg_est/20230119'
            decision = dict(digest=manifest['pending'][item]['digest'], accept=True, evidence='review-15')
            path = self.root / 'value-approvals.json'
            for change in [dict(digest='stale'), dict(accept='true'), dict(evidence=' ')]:
                path.write_text(json.dumps(dict(scope=manifest['scope'], decisions={item: decision | change})))
                with self.assertRaises(replay.ReplayDifference):
                    review.require_review(self.guard)
            path.write_text(json.dumps(dict(scope=manifest['scope'], decisions={item: decision})))
            self.assertEqual(factor_sequence.build(self.guard, 0, allow_repair=False)[0], 'complete')
            self.assertEqual(json.loads((self.root / 'value-review.json').read_bytes())['pending'], {})
            review.compare_values(self.guard, 'cne5_growth', 20230119, self.old, self.new)
            with self.assertRaisesRegex(replay.ReplayDifference, 'pending'):
                review.require_review(self.guard)

    def test_invalid_source_universe_and_pit_still_stop(self):
        for series in [self.new.iloc[:-1], self.new.rename(index={45: 718}), self.new.replace(4., float('inf'))]:
            with self.assertRaises(replay.ReplayDifference):
                review.compare_values(self.guard, 'epg_est', 20230119, self.old, series)
        with self.assertRaises(replay.ReplayDifference):
            replay.check_pit_conflict('income', ('bad',), 'epg_est', 20230119)
        self.assertEqual(self.db.execute('SELECT count(*) FROM value_changes').fetchone(), (0,))
        (self.root / 'comparison.json').write_text('{}')
        with self.assertRaises(replay.ReplayDifference):
            review.require_review(self.guard)

    def test_missing_or_changed_evidence_blocks(self):
        self.record()
        with self.db:
            self.db.execute('UPDATE value_changes SET new_value=0 WHERE secid=45')
        with self.assertRaisesRegex(replay.ReplayDifference, 'evidence changed'):
            review.require_review(self.guard)
        with self.db:
            self.db.execute('DELETE FROM value_batches')
        with self.assertRaisesRegex(replay.ReplayDifference, 'inventory changed'):
            review.begin_review(self.guard)

    def test_strict_policy_by_default(self):
        (self.root / 'comparison.json').write_text('{"differences":{}}')
        replay._policy.cache_clear()
        with self.assertRaisesRegex(replay.ReplayDifference, 'Unexpected financial'):
            self.record()
