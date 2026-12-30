"""Exercise independent disclosure receipts and local recovery of immutable replay evidence."""
from __future__ import annotations

from contextlib import closing
import csv
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin
from src.ops.financial_review_archive import collect
from src.ops.mail_policy import routine_maintenance
from src.ops.maintenance_logs import conflict_summary
from src.ops.maintenance_jobs import financial_archive as archive
from src.ops.maintenance_jobs import financial_publication as publication
from src.ops.maintenance_jobs.financial_conflicts import _baseline_inventory
from src.ops.maintenance_jobs.financial_journal import ConflictJournal, REPLAY_REVISION, journal_path
from src.ops.tasks.log_handoff import task_key

from tests.automation.fixtures.financial_inputs import december_26_inputs

__all__ = []


class ReplayArchiveTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(fin._last_candidates.cache_clear)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        (self.root / '.stfolder').mkdir()
        self.db = sqlite3.connect(self.root / 'db.sqlite')
        self.addCleanup(self.db.close)
        self.store = ConflictJournal(self.db)
        self.recorder = archive._Recorder(self.store, {'commit': 'current'})
        self.remote = self.root / 'runtime' / task_key('server') / REPLAY_REVISION

    def test_journal_location_separates_mounted_generation(self):
        from src.proj import MACHINE, PATH

        for generation, version in (('', 'v3'), ('mounted', 'v4')):
            with patch.dict('os.environ', {'LEARNDL_FINANCIAL_REPLAY_GENERATION': generation}):
                self.assertEqual(journal_path(), PATH.local / MACHINE.name / f'financial_history_replay_{version}'
                                 / 'conflicts.sqlite')

    def test_remote_retry_after_rename_uses_original_sealed_prefix_without_replay_imports(self):
        # Reopen a pre-split journal after a writer extended the event stream before acknowledgement.
        from src.proj import MACHINE

        path = self.root / MACHINE.name / 'financial_history_replay_v3' / 'conflicts.sqlite'
        path.parent.mkdir(parents=True)
        rows = ('{"kind":"review","key":"甲"}', '{"kind":"blocked","key":"乙"}')
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE events (id INTEGER PRIMARY KEY, body TEXT NOT NULL);
                CREATE TABLE pages (last_id INTEGER PRIMARY KEY, digest TEXT NOT NULL);
                CREATE TABLE pending (first_id INTEGER PRIMARY KEY, last_id INTEGER NOT NULL);
                INSERT INTO pending VALUES (1, 1);
            """)
            db.executemany('INSERT INTO events(body) VALUES (?)', [(value,) for value in rows])
        data = gzip.compress((rows[0] + '\n').encode(), mtime=0)
        first = self.remote / f'000000000001-000000000001-{sha256(data).hexdigest()}.jsonl.gz'
        first.parent.mkdir(parents=True)
        first.write_bytes(data)
        subprocess.run([sys.executable, '-c', """
from pathlib import Path
import sys
from unittest.mock import patch
from src.ops.maintenance_jobs import financial_publication as publisher
from src.proj import PATH

root = Path(sys.argv[1])
with patch.object(PATH, 'local', root), patch.dict('os.environ', {'LEARNDL_FINANCIAL_REPLAY_GENERATION': ''}):
    publisher.publish_pending(root, 'server')
    publisher.publish_pending(root, 'server')
for name in sys.modules:
    assert not name.startswith(('src.res', 'src.data', 'src.ops.financial_version_replay', 'src.ops.factor_replay',
                                'src.ops.maintenance_jobs.financial_archive', 'src.ops.maintenance_jobs.st_')), name
""", str(self.root)], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)
        self.assertEqual(first.read_bytes(), data)
        pages = sorted(self.remote.glob('*.jsonl.gz'))
        self.assertEqual([gzip.decompress(p.read_bytes()).decode() for p in pages], [r + '\n' for r in rows])
        self.assertEqual(json.loads((self.remote / 'index.json').read_bytes()), {
            'revision': 'financial_history_replay_v3', 'published': 2, 'recorded': 2, 'host': 'server',
        })
        with closing(sqlite3.connect(path)) as db:
            self.assertFalse(db.execute('SELECT * FROM pending').fetchall())
            self.assertEqual(db.execute('SELECT last_id, digest FROM pages ORDER BY last_id').fetchall(),
                             [(i, sha256(p.read_bytes()).hexdigest()) for i, p in enumerate(pages, 1)])

    def test_known_profit_conflict_reopens_only_from_approved_boundary(self):
        key = 'income/ebit/1205/20171231/20210114'
        with patch.object(self.recorder, '_classify', return_value='known'):
            for day, status in ((20210512, 'known'), (20210513, 'reopened')):
                self.assertEqual(self.recorder.conflict(key, ('1', '2'), 'ebitev_ttm', day, day, pd.DataFrame()),
                                 status)
        self.assertEqual(self.recorder.known_hits, 1)

    def test_only_issuer_supplements_differ_between_accepted_snapshots(self):
        self.assertIsNotNone(fin.INDI.supplements)
        assert fin.INDI.supplements is not None
        current = fin.INDI.supplements.replay_inputs()
        with self.assertRaisesRegex(RuntimeError, 'Unexpected supplemental'):
            archive.issuer_additions(current)
        inputs = december_26_inputs(current)
        self.assertEqual(sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(), archive._AFTER_ISSUER)
        fields = ('bps', 'diluted2_eps', 'tangible_asset', 'invest_capital', 'roic')
        before = {k: v for k, v in inputs.items() if not k.startswith(tuple(f'indicator/{f}/920469/' for f in fields))}
        self.assertEqual(len(inputs) - len(before), 33)
        self.assertEqual(archive.issuer_additions(inputs).keys(), inputs.keys() - before.keys())
        with self.assertRaisesRegex(RuntimeError, 'Unexpected supplemental'):
            archive.issuer_additions(inputs | {'indicator/bps/1001/20231231/20240427': '1.0'})
        self.assertEqual(sha256(json.dumps(before, sort_keys=True).encode()).hexdigest(), archive._BEFORE_ISSUER)

    def test_expected_prelisting_retains_raw_event_without_a_pending_hit(self):
        from src.data.loader import DATAVENDOR
        key = 'income/ebit/1205/20171231/20210114'
        review = fin.earnings_review()
        pair = review.decisions[1205, 20171231, 20210114]
        self.recorder.identity.update(dirty=False, inputs=archive._BEFORE_ISSUER)
        entry = dict(candidates='99|100', blocked_days='20210114')
        receipt = dict(status='blocked', candidate_check='same', blocked_days=[20210114], pit={'20210114': dict(blocked=True)})
        self.store.append('review', key, self.recorder.identity, dict(entry=entry, receipt=receipt))
        recorder = archive._Recorder(self.store, dict(commit='new', dirty=False, inputs=archive._AFTER_ISSUER,
                                                    earnings=review.digest))
        rows = pd.DataFrame(dict(_profit_row=[pair.chosen, pair.alternate], ebit=[100., 99.]))
        args = key, ('100', '99'), 'ebitev_ttm'
        with patch.object(DATAVENDOR, 'secid', return_value=np.array([42])):
            self.assertEqual(recorder.conflict(*args, 20210512, 20210512, rows), 'known')
            self.assertEqual(recorder.known_hits, 0)
            self.assertEqual(recorder.conflict(*args, 20210513, 20210512, rows), 'known')
            self.assertEqual(recorder.known_hits, 1)
            self.assertEqual(recorder.conflict(*args, 20210513, 20210513, rows), 'reopened')
            rows.loc[0, '_profit_row'] = 'changed'
            self.assertEqual(recorder.conflict(*args, 20210512, 20210512, rows), 'unverified')
        with patch.object(recorder, '_classify', side_effect=RuntimeError('lookup failed')):
            with self.assertRaisesRegex(RuntimeError, 'lookup failed'):
                recorder.conflict(*args, 20210512, 20210512, rows)
        publication.publish_pages(self.store, self.root, 'server')
        with collect(self.remote, self.root / 'output').open(encoding='utf-8-sig') as stream:
            case, = csv.DictReader(stream)
        self.assertEqual((case['prelisting_events'], case['blocked_events']), ('1', '4'))

    def test_reviewed_pair_is_still_blocked_until_listing_and_requires_both_digests(self):
        key = 'income/_whole_row/601528/20101231/20141124'
        records = pd.DataFrame([dict(secid=601528, vendor_date=20141124, operation='select',
                                     status='confirmed', eligible_from=20210625, selected='a', candidates='a|b|c')])
        rows = pd.DataFrame({'_vendor_digest': ['a', 'b']})
        with (patch('src.data.loader.financial_versions.active_financial_versions') as active,
              patch('src.data.loader.DATAVENDOR') as vendor):
            active.return_value.period.return_value = records
            vendor.all_stocks = pd.DataFrame({'secid': [601528], 'list_dt': [20210625]})
            vendor.secid.return_value = np.array([42])
            check = archive._reviewed_before_listing
            self.assertTrue(check(key, ('a', 'b'), 20150119, 20150119, rows))
            self.assertFalse(check(key, ('a', 'b'), 20210625, 20150119, rows))
            self.assertFalse(check(key, ('a', 'b'), 20150119, 20150120, rows))
            self.assertFalse(check(key, ('a', 'x'), 20150119, 20150119, rows))
            vendor.secid.return_value = np.array([601528])
            self.assertFalse(check(key, ('a', 'b'), 20150119, 20150119, rows))

    def test_only_unchanged_reviewed_blocks_are_summarized_across_resume(self):
        key = 'income/ebit/42/20201231/20210401'
        self.recorder.identity.update(dirty=False, inputs='same')
        entry = dict(candidates='99|100', blocked_days='20210401')
        receipt = dict(candidate_check='same', blocked_days=[20210401],
                       pit={'20210401': dict(blocked=True), '20210405': dict(blocked=False)})
        self.store.append('review', key, self.recorder.identity, dict(entry=entry, receipt=receipt))
        recorder = archive._Recorder(self.store, dict(commit='new', dirty=False, inputs='same'))
        rows = pd.DataFrame(dict(secid=42, ann_date=20210401, end_date=20201231, update_flag=1, ebit=[100., 99.]))
        with (fin.financial_conflict_recorder(recorder.conflict), fin.financial_conflict_context('rank', factor_day=20210406),
              patch.object(fin.Logger, 'warning') as warning, patch.object(fin.Logger, 'info') as info):
            for amount in [100., 101., 101., 100., 101., 100.]:
                rows.loc[0, 'ebit'] = amount
                result = fin._select_pit_rows(rows, 'ebit', 20210404, 'income')
                self.assertTrue(result.ebit.isna().all())
            self.assertEqual(warning.call_count, 2)
            self.assertIn('review=changed', warning.call_args.args[0])
            fin._select_pit_rows(rows, 'ebit', 20210405, 'income')
            self.assertIn('review=reopened', warning.call_args.args[0])
            recorder.identity['inputs'] = 'other'
            fin._select_pit_rows(rows, 'ebit', 20210404, 'income')
            self.assertIn('review=unverified', warning.call_args.args[0])
            recorder.flush_summary()
            self.assertIn('keys=1 hits=3', info.call_args.args[0])
            self.assertEqual(self.db.execute('SELECT count(*) FROM events').fetchone()[0], 9)
        with patch.object(fin.Logger, 'warning') as daily:
            fin._select_pit_rows(rows, 'ebit', 20210404, 'income')
            daily.assert_called_once()

    def test_new_null_and_later_only_blocks_are_distinct(self):
        key = 'indicator/eps/1/20200331/20200430'
        self.recorder.identity.update(dirty=False, inputs='same')
        entry = dict(candidates='null|0', blocked_days='20210101')
        receipt = dict(candidate_check='same', blocked_days=[20210101],
                       pit={'20200430': dict(blocked=False), '20210101': dict(blocked=True)})
        self.store.append('review', key, self.recorder.identity, dict(entry=entry, receipt=receipt))
        values = ('0.0', 'null')
        self.assertEqual(self.recorder._classify(key, values, 20201231), 'reopened')
        self.assertEqual(self.recorder._classify(key, values, 20210101), 'known')
        self.assertEqual(self.recorder._classify(key, ('0', '1'), 20210101), 'changed')
        self.assertEqual(self.recorder._classify(key.replace('/1/', '/2/'), values, 20210101), 'new')

    def test_review_reason_survives_legacy_notice_state_and_reversions(self):
        self.db.execute('CREATE TABLE pit_notice_state(scope TEXT PRIMARY KEY,candidates TEXT,hits INTEGER)')
        path = self.root / 'segment.log'
        known = 'Known PIT observations | keys=12 hits=45'
        path.write_text(known)
        detail = conflict_summary(path, db=self.db)
        self.assertIn('summarized=45', detail)
        self.assertTrue(routine_maintenance('continuous_maintenance', 'stage progress', detail))
        line = "Financial PIT conflict income/ebit secid=42 end=20201231 ann=20210401 candidates=('1', '2') factor=rank"
        for suffix in ('', ' review=new', ' review=reopened', ' review=changed', ' review=reopened'):
            path.write_text(known + '\n' + line + suffix)
            detail = conflict_summary(path, db=self.db)
            self.assertIn('summarized=45', detail)
            self.assertFalse(routine_maintenance('continuous_maintenance', 'stage progress', detail))
            self.assertIn('Repeated PIT', conflict_summary(path, db=self.db))
        path.write_text(line + ' review=changed\n' + line + ' review=reopened')
        self.assertIn('Financial PIT conflicts', conflict_summary(path, db=self.db))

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
        with (fin.financial_conflict_recorder(self.recorder.conflict),
              patch.object(fin.Logger, 'warning') as warning):
            for day in (20210402, 20210403):
                with fin.financial_conflict_context('test_replay_42', factor_day=day):
                    result = fin._select_pit_rows(rows, 'revenue', 20210401, 'income')
                    self.assertTrue(result.revenue.isna().all())
            warning.assert_called_once()
        publication.publish_pages(self.store, self.root, 'server')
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
        with (fin.financial_conflict_recorder(self.recorder.conflict), patch.object(fin.Logger, 'warning')):
            fin._select_pit_rows(rows, 'eps', 20220421, 'indicator')
        self.recorder.conflict('income/ebit/1/20211231/20220421', ('1', '2'), 'ep', np.int64(20220422),
                              np.int64(20220421), rows)
        first, last = [json.loads(value) for value, in self.db.execute('SELECT body FROM events ORDER BY id')]
        self.assertEqual([row['_vendor_code'] for row in first['rows']], rows.ts_code.tolist())
        self.assertEqual((last['factor_day'], last['asof']), (20220422, 20220421))

    def test_page_retry_does_not_change_its_extent_and_gap_never_replaces_local_report(self):
        for value in range(2):
            self.store.append('review', 'indicator/roic/920489/20211231/20220421', self.recorder.identity,
                              {'receipt': dict(status='observed', candidate_check='same', blocked_days=[value])})
        with patch.object(publication.RUNTIME_STATE.__class__, 'publish_bytes', side_effect=OSError):
            with self.assertRaises(OSError):
                publication.publish_pages(self.store, self.root, 'server')
        self.store.append('review', 'balance/money_cap/1/20220930/20221010', self.recorder.identity,
                          {'receipt': dict(status='missing', candidate_check='same')})
        publication.publish_pages(self.store, self.root, 'server')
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
