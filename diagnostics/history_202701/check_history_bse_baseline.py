"""Audit historical BSE quantities, protected fields, physical codes and control digests offline."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from unittest import TestCase, skipUnless

import numpy as np
import pandas as pd

from src.proj import PATH
from diagnostics.history_202701.history_bse_baseline import _patch, build

__all__ = []


@skipUnless((PATH.rslt_custom / 'history_governance/bse_sources/server.jsonl').is_file(),
            'Historical BSE evidence is local to the audit host')
class BaselineTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = json.loads(build())
        cls.rows = cls.book['rows']

    def test_reviewed_scope_is_exact(self):
        self.assertEqual(self.book['version'], 'bse_202111_v1')
        self.assertEqual(self.book['available_from'], 20270102)
        mapping = (PATH.resource / 'default_data/mapping/code/secid.json').read_bytes()
        self.assertEqual(sha256(mapping).hexdigest(), self.book['mapping_sha256'])
        mapped = json.loads(mapping)
        keys = [(r['date'], r['secid']) for r in self.rows]
        self.assertEqual(keys, sorted(set(keys)))
        self.assertEqual(Counter(t for t, _ in keys), {20211115: 3, 20211116: 78})
        for r in self.rows:
            self.assertEqual(mapped[str(r['physical'])], r['secid'])
            self.assertNotIn(r['physical'], [832317, 833874, 833994])
            self.assertLess(r['limits']['down_limit'], r['limits']['up_limit'])

    def test_missing_rows_preserve_original_identifiers_and_omit_dividends(self):
        additions = [r for r in self.rows if r['day']['before'] is None]
        self.assertEqual({(r['date'], r['physical']) for r in additions},
                         {(d, i) for d in (20211115, 20211116) for i in (430198, 836433, 834765)})
        units, amount = 0., 0.
        for r in additions:
            for key in ('day', 'day_val'):
                self.assertIsNone(r[key]['control_sha256'])
                self.assertIsNone(r[key]['before'])
            q, v = r['day']['after'], r['day_val']['after']
            self.assertIsNone(v['dv_ratio'])
            self.assertIsNone(v['dv_ttm'])
            self.assertEqual(q['close'], v['close'])
            self.assertAlmostEqual(q['close'], v['total_mv'] / v['total_share'])
            self.assertAlmostEqual(q['vwap'], q['amount'] / q['volume'])
            self.assertEqual(q['adjfactor'], {430198: 1.837, 836433: 1.0578, 834765: 1.}[r['physical']])
            units += q['volume']
            amount += q['amount']
        self.assertAlmostEqual(units * 1000, 12438360.)
        self.assertAlmostEqual(amount * 1000, 136251679., places=5)

    def test_reviewed_updates_keep_original_basis_and_correct_turnover(self):
        updates = [r for r in self.rows if r['day']['before'] is not None]
        self.assertEqual(len(updates), 75)
        fields = Counter()
        volume, amount = 0., 0.
        for r in updates:
            self.assertEqual(r['date'], 20211116)
            for key in ('day', 'day_val'):
                row = r[key]
                self.assertEqual(row['before'].keys(), row['after'].keys())
                self.assertEqual(len(row['control_sha256']), 64)
                for field, value in row['after'].items():
                    self.assertNotEqual(value, row['before'][field])
                    fields[key, field] += 1
            q, v, old = r['day']['after'], r['day_val']['after'], r['day']['before']
            self.assertEqual(q.get('close'), v.get('close'))
            self.assertAlmostEqual(q['vwap'], q['amount'] / q['volume'])
            self.assertEqual(round(q['turn_fl'], 4), v['turnover_rate'])
            self.assertEqual(round(q['turn_fr'], 4), v['turnover_rate_f'])
            self.assertGreater(q['volume'], old['volume'])
            self.assertGreater(q['amount'], old['amount'])
            volume += q['volume'] - old['volume']
            amount += q['amount'] - old['amount']
        self.assertAlmostEqual(volume * 1000, 2234730., places=5)
        self.assertAlmostEqual(amount * 1000, 36339943., places=5)
        self.assertEqual(fields, {
            **{('day', f): 75 for f in ('volume', 'amount', 'turn_tt', 'turn_fl', 'turn_fr', 'vwap')},
            **{('day', f): 56 for f in ('close', 'pctchange')},
            **{('day_val', f): 75 for f in ('turnover_rate', 'turnover_rate_f')},
            **{('day_val', f): 56 for f in ('close', 'total_mv', 'circ_mv', 'pb', 'ps', 'ps_ttm')},
            ('day_val', 'pe'): 55, ('day_val', 'pe_ttm'): 55,
        })


class ControlTest(TestCase):
    def test_control_binds_unchanged_values_without_negative_zero(self):
        old = pd.Series({'secid': 835305, 'status': -0., 'adjfactor': 3.2584, 'close': 21.22, 'pe': np.nan})
        new = pd.Series({'status': 1., 'adjfactor': 1., 'close': 21.24, 'pe': np.nan})
        change = _patch(old, new, ('close',))
        self.assertEqual(change['before'], {'close': 21.22})
        self.assertEqual(change['after'], {'close': 21.24})
        digest = sha256(b'{"adjfactor":3.2584,"close":21.22,"pe":null,"status":0.0}').hexdigest()
        self.assertEqual(change['control_sha256'], digest)
        old['adjfactor'] = 1.
        self.assertNotEqual(_patch(old, new, ('close',))['control_sha256'], digest)
        with self.assertRaisesRegex(ValueError, 'schema'):
            _patch(old, new.drop('pe'), ('close',))
        with self.assertRaisesRegex(ValueError, 'non-comparable'):
            _patch(old, old, ('close',))
