"""Exercise independent disclosure receipts and local recovery of immutable replay evidence."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin
from src.ops.financial_review_archive import collect
from src.ops.maintenance_jobs import financial_archive as archive
from src.ops.maintenance_jobs.financial_conflicts import _baseline_inventory
from src.ops.tasks.log_handoff import task_key


class ReplayArchiveTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        (self.root / '.stfolder').mkdir()
        self.db = sqlite3.connect(self.root / 'db.sqlite')
        self.addCleanup(self.db.close)
        self.journal = archive._Journal(self.db, {'commit': 'current'})
        self.remote = self.root / 'runtime' / task_key('server') / archive.REPLAY_REVISION

    def test_baseline_and_notices_have_distinct_keys_and_later_boundaries(self):
        inventory = _baseline_inventory()
        self.assertEqual(len(inventory), 1382)
        self.assertEqual(sum(v.get('review') == 'pending' and v.get('baseline_status') == 'blocked'
                             for v in inventory.values()), 606)
        self.assertEqual(inventory['indicator/roic/920489/20211231/20220421']['blocked_days'], '20260131')
        key = 'income/ebit/301178/20210630/20211028'
        self.assertEqual(inventory[key]['earlier_review'], 'ambiguous')
        self.assertFalse(inventory[key]['preferred_candidate'])

    def test_replays_capture_warning_suppression_and_each_factor_day(self):
        rows = pd.DataFrame(dict(secid=42, ann_date=20210401, end_date=20201231, update_flag=1, revenue=[100., 99.]))
        with (fin.financial_conflict_recorder(self.journal.conflict),
              patch.object(fin.Logger, 'warning') as warning):
            for day in (20210402, 20210403):
                with fin.financial_conflict_context('test_replay_42', factor_day=day):
                    result = fin._select_pit_rows(rows, 'revenue', 20210401, 'income')
                    self.assertTrue(result.revenue.isna().all())
            warning.assert_called_once()
        self.journal.publish(self.root, 'server')
        result = collect(self.remote, self.root / 'output')
        with result.open(encoding='utf-8-sig') as stream:
            summaries = list(csv.DictReader(stream))
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0]['blocked_events'], '2')
        self.assertEqual(json.loads(summaries[0]['factor_days']), [20210402, 20210403])
        self.assertEqual(summaries[0]['cohort'], 'new')
        self.assertEqual(json.loads(summaries[0]['asof']), [20210401])

    def test_numpy_dates_and_vendor_alias_remain_readable(self):
        rows = pd.DataFrame(dict(secid=920489, ts_code=['430489.BJ', '920489.BJ'],
                                 ann_date=20220421, end_date=20211231, update_flag=1, eps=[1., 2.]))
        with (fin.financial_conflict_recorder(self.journal.conflict), patch.object(fin.Logger, 'warning')):
            fin._select_pit_rows(rows, 'eps', 20220421, 'indicator')
        self.journal.conflict('income/ebit/1/20211231/20220421', ('1', '2'), 'ep', np.int64(20220422),
                              np.int64(20220421), rows)
        first, last = [json.loads(value) for value, in self.db.execute('SELECT body FROM events ORDER BY id')]
        self.assertEqual([row['_vendor_code'] for row in first['rows']], rows.ts_code.tolist())
        self.assertEqual((last['factor_day'], last['asof']), (20220422, 20220421))

    def test_page_retry_does_not_change_its_extent_and_gap_never_replaces_local_report(self):
        for value in range(2):
            self.journal.append('review', 'indicator/roic/920489/20211231/20220421',
                                {'receipt': dict(status='observed', candidate_check='same', blocked_days=[value])})
        with patch.object(archive.RUNTIME_STATE.__class__, 'publish_bytes', side_effect=OSError):
            with self.assertRaises(OSError):
                self.journal.publish(self.root, 'server')
        self.journal.append('review', 'balance/money_cap/1/20220930/20221010',
                            {'receipt': dict(status='missing', candidate_check='same')})
        self.journal.publish(self.root, 'server')
        pages = sorted(self.remote.glob('*.jsonl.gz'))
        self.assertEqual(len(pages), 2)
        self.assertTrue(pages[0].name.startswith('000000000001-000000000002-'))
        result = collect(self.remote, self.root / 'output')
        old = result.read_bytes()
        pages[0].write_bytes(b'invalid')
        with self.assertRaises(ValueError):
            collect(self.remote, self.root / 'output')
        pages[0].unlink()
        with self.assertRaises(ValueError):
            collect(self.remote, self.root / 'output')
        self.assertEqual(result.read_bytes(), old)
