"""Exercise ST coverage, interrupted maintenance and the reviewed replay barrier."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.util.stock_info import INFO, use_st_history
from src.data.util.st_history import STHistory
from src.ops import maintenance_stages as stages, maintenance_work as work
from src.ops.maintenance_jobs import st_history as job, st_microcap, st_universe
from src.ops.scheduling import data_maintenance as control
from src.proj import CALENDAR, DB, PATH
from src.proj.db.interface.db_path import DBPath

__all__ = []


class STMaintenanceTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for module in (work, stages, control):
            self.enterContext(patch.object(module, 'runtime_dir', return_value=self.root))
        for key in ('db', 'lc_machine', 'export', 'interim'):
            self.enterContext(patch.object(PATH, key, self.root / key))
        for src, key in [('trade', 'day'), ('exposure', 'st')]:
            paths = DBPath(src, key)
            paths.clear_date_cache()
            self.addCleanup(paths.clear_date_cache)
        self.enterContext(patch.object(job, 'disk_reserve_gib', return_value=0))
        self.enterContext(patch.object(CALENDAR, 'range', return_value=np.array([20240104, 20240105])))
        self.sessions = np.array([20240103, 20240104, 20240105])
        self.stocks = pd.DataFrame(dict(secid=[1, 2, 3, 4], exchange_name='SSE',
                                        list_dt=20220101, delist_dt=99991231))
        self.names = pd.DataFrame([
            (1, 'ST甲', 20240103, 99991231, 20240102, '其他'),
            (2, '乙', 20240103, 20240104, 20240102, '其他'),
            (2, '*ST乙', 20240105, 99991231, 20240104, '*ST'),
            (4, '丁退', 20240103, 99991231, 20240102, '退市整理期'),
        ], columns=['secid', 'name', 'start_date', 'end_date', 'ann_date', 'change_reason'])
        self.history = STHistory(self.stocks, self.names, self.sessions)
        self.load = self.enterContext(patch.object(STHistory, 'load', return_value=self.history))
        for day in [20240104, 20240105]:
            DB.save(pd.DataFrame({'secid': [1]}), 'trade', 'day', day, vb_level='never')
        self.guard = control.Checkpoint()
        self.pulse = self.enterContext(patch.object(control.Checkpoint, '__call__'))
        self.task = next(j for j in work._continuous() if j.identity == 'st_history')
        stages.reconcile([self.task], 1, 'test')
        self.reports = stages.StageReports()
        self.reports.job = self.task
        self.guard.stage_reports = self.reports

    def execute(self):
        self.reports.confirmed.clear()
        with self.reports.capture():
            return job.run(self.guard, 0.)[0]

    def test_reviewed_rename_requires_both_cutoffs_and_all_four_sources(self):
        directory = PATH.lc_machine / 'st_history_v1'
        directory.mkdir(parents=True, exist_ok=True)
        approved = job._REVIEWED_NAME_UPDATE
        with closing(sqlite3.connect(directory / 'progress.sqlite')) as db:
            db.execute('CREATE TABLE checkpoints (stage TEXT, item TEXT, value TEXT)')

            def verify(case: job._ReplaySources) -> None:
                with db:
                    db.execute('DELETE FROM checkpoints')
                    receipt = dict(through=case.accepted_through, source=case.accepted)
                    db.execute('INSERT INTO checkpoints VALUES (?,?,?)',
                               ('st_history_v1', 'accepted', json.dumps(receipt)))
                sources = {case.through: case.live_at_replay_cutoff,
                           case.accepted_through: case.live_at_acceptance_cutoff}
                with patch.object(self.history, 'fingerprint', side_effect=sources.__getitem__):
                    job.verify_replay_source(case.through, case.frozen)

            verify(approved)
            for case in (replace(approved, through=20261224),
                         replace(approved, accepted_through=20261230),
                         replace(approved, accepted='different'),
                         replace(approved, frozen='different'),
                         replace(approved, live_at_acceptance_cutoff='different'),
                         replace(approved, live_at_replay_cutoff='different')):
                with self.subTest(case=case), self.assertRaisesRegex(ValueError, 'ST sources differ'):
                    verify(case)

    def test_interruption_resume_backup_and_v4_source_guard(self):
        first = DB.path('exposure', 'st', 20240104)
        DB.save(self.history.day(20240104).assign(st=False), 'exposure', 'st', 20240104, vb_level='never')
        old = first.read_bytes()

        def interrupt(**position):
            if position.get('item') == '20240105':
                raise control.MaintenanceYield('upgrade')

        self.pulse.side_effect = interrupt
        with self.assertRaises(control.MaintenanceYield):
            self.execute()
        stamp = first.stat().st_ino
        self.assertNotEqual(first.read_bytes(), old)
        self.assertEqual(next(first.parent.glob('.*_backup/' + first.name)).read_bytes(), old)
        self.assertEqual(DB.load('exposure', 'st', 20240104).st_days.iloc[0], 2)
        self.pulse.side_effect = None
        with (patch.object(st_microcap, '_replay', side_effect=[False, True]) as micro,
              patch.object(st_microcap, '_market', return_value=True) as market):
            self.assertEqual(self.execute(), 'waiting on data')
            market.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'does not cover'):
                job.verify_replay_source(20240105, '')
            self.assertEqual(self.execute(), 'complete')
            self.assertEqual(self.execute(), 'complete')
            self.assertEqual(micro.call_count, 2)
            market.assert_called_once()
        self.assertEqual(first.stat().st_ino, stamp)
        with closing(work._db()) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM continuous_stages WHERE state='complete'").fetchone(), (5,))
        job.verify_replay_source(20240104, self.history.fingerprint(20240104))
        with self.assertRaisesRegex(ValueError, 'differ'):
            job.verify_replay_source(20240104, 'mismatch')
        self.load.return_value = STHistory(self.stocks, self.names.replace('ST甲', '甲'), self.sessions)
        self.assertEqual(self.execute(), 'paused')

    def test_missing_date_and_concurrent_output_block_downstream(self):
        with patch.object(DB, 'dates', return_value=[20240105]), patch.object(st_universe, 'universe') as pools:
            self.assertEqual(self.execute(), 'waiting on data')
            pools.assert_not_called()
        with patch.object(st_universe, 'universe', return_value=False):
            self.assertEqual(self.execute(), 'waiting on data')
        DB.path('exposure', 'st', 20240104).unlink()
        with self.assertRaisesRegex(ValueError, 'changed after verification'):
            self.execute()

    def test_effective_status_advance_notice_and_missing_name_are_distinct(self):
        events = self.names.iloc[[2, 3]].rename(columns={'ann_date': 'ann_dt'})
        events = events.assign(entry_dt=events.ann_dt, remove_dt=events.end_date)
        with (patch.object(INFO, 'ensure_initiation'), patch.object(INFO, '_st_add', events, create=True),
              patch.object(INFO, '_st_del', events.iloc[:0], create=True)):
            with use_st_history(20240105):
                self.assertEqual(set(INFO.get_st(20240104).secid), {2, 4})
                flags = INFO.get_data_exclusions(20240104).set_index('secid')
                self.assertEqual(set(flags.index), {1, 2, 3, 4})
                self.assertTrue(flags.st.loc[1])
                self.assertFalse(flags.st.loc[2])
                self.assertTrue(pd.isna(flags.st.loc[3]))
                self.assertFalse(flags.st.loc[4])
                self.assertTrue(INFO.get_data_exclusions(20240105).set_index('secid').st.loc[2])
                with use_st_history(20240105, first_partition=20240104):
                    INFO.get_data_exclusions(20240103)
                    with self.assertRaises(FileNotFoundError):
                        INFO.get_data_exclusions(20240104)
                pd.testing.assert_frame_equal(INFO.get_data_exclusions(20240104).set_index('secid'), flags)

    def test_cutoff_ignores_only_future_changes_and_rejects_duplicate_page(self):
        names = self.names.copy()
        names.loc[2, 'ann_date'] = 20240105
        changed = STHistory(self.stocks, names, self.sessions)
        self.assertNotEqual(changed.fingerprint(20240104), self.history.fingerprint(20240104))
        prior = STHistory(self.stocks, names.drop(index=2), self.sessions)
        self.assertEqual(changed.fingerprint(20240104), prior.fingerprint(20240104))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            STHistory(self.stocks, pd.concat([names, names]), self.sessions).fingerprint(20240105)

    def test_st_precedes_focused_replay_and_does_not_unpause_it(self):
        jobs = work._continuous()
        root = PATH.lc_machine / 'financial_version_replays' / 'v4'
        root.mkdir(parents=True)
        for name in ('paused.json', 'focus-v4'):
            (root / name).touch()
        waiting = {self.task.key, work.JOB_KEY, next(j.key for j in jobs if j.identity == 'ht_master_backfill')}
        states = {j.key: ('complete', '', 0.) for j in jobs if j.key not in waiting}
        states[work.JOB_KEY] = ('paused', 'review', 900.)
        with patch.object(work, 'baseline_ready', return_value=True):
            remaining = work._remaining(jobs, states)
            self.assertEqual([k for k, deadline in remaining.items() if deadline == 0], [self.task.key])
            self.assertEqual(remaining[work.JOB_KEY], float('inf'))
            states[self.task.key] = ('complete', '', 0.)
            self.assertEqual(work._remaining(jobs, states)[work.JOB_KEY], 900.)
            self.assertTrue((root / 'paused.json').exists())
