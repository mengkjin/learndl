"""Verify shadow replay stops on unplanned factor and disclosure changes."""
from __future__ import annotations

from errno import EXDEV
from itertools import product
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from src.ops import financial_version_replay as replay
from src.ops.financial_version_audit import combine_archives
from src.ops.scheduling import data_maintenance as maintenance
from src.data.loader.financial_versions import source_row_digest
from src.proj import DB
from src.proj.db.io.mmap import ArrayMemoryMap, isolated_mmap_publication
from src.proj.db.io.vendor_versions import AVAILABLE_FROM, DOWNLOADED_AT

__all__ = []


class FinancialVersionReplayTest(unittest.TestCase):
    def test_isolated_progress_preserves_work_and_workers_without_faking_safe_boundaries(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(maintenance, '_directory', return_value=root))
        self.enterContext(patch.dict(os.environ, LEARNDL_MANAGED_RUN='probe'))
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        child = replay._IsolatedCheckpoint(root, db)
        self.addCleanup(child.close)
        parent = replay.Checkpoint()
        parent.position.update(task='financial_history_replay')
        progress = root / 'progress.json'

        def forward(previous: int) -> int:
            return replay._forward_progress(parent, json.loads(progress.read_bytes()), previous)

        child(task='financial_history_replay', stage='pit_scan')
        replay.show_progress(child, 'Financial PIT', 433, 454, 'partitions')
        child(stage='pit_scan', item='indicator/20250630/920469')
        count = forward(0)
        row = maintenance.read(maintenance.TASK)
        self.assertEqual(row['work_progress'], child.work_progress)
        self.assertEqual(row['work_progress']['done'], 433)
        self.assertEqual(row['factor_replay'], {'isolated_checkpoints': count})

        child(stage='values', item='factor')
        count = forward(count)
        self.assertIsNone(maintenance.read(maintenance.TASK)['work_progress'])
        replay.show_progress(child, 'factor_values', 25, 100, 'factor_dates')
        workers = [maintenance.ReplayWorker(pid=n, phase='calculating', date=20250102, factor='factor')
                   for n in range(1, 5)]
        child.parallel_observation(workers, [], force=True)
        checkpoint = maintenance.read('checkpoint-probe')
        self.assertEqual(forward(count), count)
        active = maintenance.read(maintenance.TASK)
        self.assertEqual(active['factor_replay_activity']['workers'], workers)
        self.assertEqual(active['work_progress']['done'], 25)
        self.assertEqual(maintenance.read('checkpoint-probe'), checkpoint)

        metrics = dict(workers=4, limit=4, throughput=1.5, peak_bytes=4096, coverage=1., ranges=[])
        child.parallel_boundary(metrics)
        count = forward(count)
        self.assertEqual(maintenance.read(maintenance.TASK)['factor_replay'],
                         dict(metrics, isolated_checkpoints=count))
        checkpoint = maintenance.read('checkpoint-probe')
        child.parallel_observation([], [], force=True)
        child.parallel_finished()
        self.assertEqual(forward(count), count)
        row = maintenance.read(maintenance.TASK)
        self.assertEqual(row['factor_replay_activity']['workers'], [])
        self.assertNotIn('workers', row['factor_replay'])
        self.assertEqual(maintenance.read('checkpoint-probe'), checkpoint)
        child(stage='labels', item='')
        forward(count)
        self.assertNotIn('factor_replay_activity', maintenance.read(maintenance.TASK))

    def test_coordinate_skips_old_snapshot_and_forwards_fast_exit(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(maintenance, '_directory', return_value=root))
        self.enterContext(patch.object(maintenance, '_system_request', return_value=None))
        self.enterContext(patch.object(maintenance, '_yield_reason', return_value=None))
        self.enterContext(patch.dict(os.environ, LEARNDL_MANAGED_RUN='probe'))
        guard = replay.Checkpoint()
        self.addCleanup(guard.close)
        path = root / 'progress.json'
        path.write_text(json.dumps(dict(stage='old', checkpoints=999)))
        with patch.object(replay.subprocess, 'Popen') as launch:
            child = launch.return_value.__enter__.return_value
            child.wait.return_value = 0
            self.assertEqual(replay._coordinate(root, root, ['probe'], guard), 0)
            self.assertNotIn('factor_replay', guard.position)

            def finish(timeout: int):
                path.write_text(json.dumps(dict(stage='pit_scan', item='summary', checkpoints=3,
                                                work_progress=dict(step='Financial PIT', done=454, total=454,
                                                                   unit='partitions', last_completed=''))))
                return 0

            child.wait.side_effect = finish
            self.assertEqual(replay._coordinate(root, root, ['probe'], guard), 0)
            self.assertEqual(maintenance.read(maintenance.TASK)['work_progress']['done'], 454)

    def test_frozen_baseline_requires_admitted_indicator_row_and_knowledge_day(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            receipts = root / 'indicator-imports'
            receipts.mkdir()
            data = {'secid': 1, 'ann_date': 20260401, 'eps': 1.}
            path = receipts / 'indicator-20251231.json'
            path.write_text(json.dumps({'knowledge_day': 20260403, 'added': 1, 'digests': [source_row_digest(data)]}))
            original = pd.DataFrame([data]).assign(**{AVAILABLE_FROM: 20260402, DOWNLOADED_AT: pd.NaT})
            with (patch('src.data.download.tushare.basic.financial_history.indicator_import_receipts', return_value=(path,)),
                  patch.object(DB, 'load', return_value=original) as load):
                with self.assertRaisesRegex(replay.ReplayDifference, 'missing admitted indicator history'):
                    replay._verify_indicator_import(root)
                load.return_value = original.assign(**{AVAILABLE_FROM: 20260403})
                self.assertEqual(len(replay._verify_indicator_import(root)), 64)

    def test_managed_replay_waits_for_baseline_and_does_not_retry_paused_or_computed(self):
        with TemporaryDirectory() as folder:
            machine = Path(folder)
            root = machine / 'financial_version_replays' / 'v4'
            root.mkdir(parents=True)
            with patch.object(replay, 'PATH', SimpleNamespace(lc_machine=machine)), patch.object(replay, '_launch') as launch:
                state, _ = replay.run_managed(replay.Checkpoint(), 0.)
                self.assertEqual(state, 'waiting on data')
                (root / 'computed.json').write_text('{}')
                state, reason = replay.run_managed(replay.Checkpoint(), 0.)
                self.assertEqual(state, 'waiting on data')
                self.assertIn('production cutover', reason)
                (root / 'paused.json').write_text('{}')
                state, _ = replay.run_managed(replay.Checkpoint(), 0.)
                self.assertEqual(state, 'paused')
                launch.assert_not_called()

    def test_operator_hold_blocks_replay_even_without_pause(self):
        with TemporaryDirectory() as folder:
            machine = Path(folder)
            root = machine / 'financial_version_replays' / 'v4'
            root.mkdir(parents=True)
            hold = root / 'hold-after-values.json'
            hold.touch()
            with patch.object(replay, 'PATH', SimpleNamespace(lc_machine=machine)), patch.object(replay, '_launch') as launch:
                state, reason = replay.run_managed(replay.Checkpoint(), 0.)
                self.assertEqual(state, 'paused')
                self.assertIn('held after values', reason)
                launch.assert_not_called()
            with patch.object(replay, 'preflight') as preflight:
                with self.assertRaisesRegex(replay.ReplayDifference, 'held after values'):
                    replay._launch(root, machine, replay.Checkpoint())
                with self.assertRaisesRegex(replay.ReplayDifference, 'held after values'):
                    replay._check_values_hold(root.parent / 'cne5_adj_v1')
                preflight.assert_not_called()
            self.assertTrue(hold.exists())

    def test_generation_rejects_missing_admission_or_recreated_overlay(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = root / 'snapshot'
            replay._prepare_generation(root, baseline)
            upper = root / 'data-upper'
            (upper / 'published').touch()
            with self.assertRaisesRegex(replay.ReplayDifference, 'admission record'):
                replay._prepare_generation(root, baseline)
            (root / 'admission.sqlite').touch()
            with self.assertRaisesRegex(replay.ReplayDifference, 'admission record'):
                replay._prepare_generation(root, baseline)
            (root / 'admission.sqlite').unlink()
            with replay._open_admission(root, {'snapshot': 'old'}):
                pass
            replay._prepare_generation(root, baseline)
            with self.assertRaisesRegex(replay.ReplayDifference, 'inputs changed'):
                with replay._open_admission(root, {'snapshot': 'other'}):
                    pass
            upper.rename(root / 'saved-data-upper')
            upper.mkdir()
            with self.assertRaisesRegex(replay.ReplayDifference, 'directories or baseline changed'):
                replay._prepare_generation(root, baseline)

    def test_surviving_receipts_require_their_published_upper_layer_files(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            baseline = root / 'snapshot'
            output = Path('DataBlock/fit/X_style.mmap')
            replay._prepare_generation(root, baseline)
            staged = root / 'interim-upper' / 'staged'
            staged.mkdir()
            (staged / 'index.pt').write_bytes(b'coordinates')
            (staged / 'data.bin').write_bytes(b'arrays')
            identity = {'snapshot': 'old'}
            upper = root / 'interim-upper' / output
            upper.parent.mkdir(parents=True)
            with (replay._open_admission(root, identity) as admission,
                  patch.object(replay.PATH, 'interim', root / 'interim-upper'),
                  patch.object(replay.Checkpoint, '__init__', return_value=None)):
                guard = replay._IsolatedCheckpoint(root, admission)
                guard.record_publication(replay.PATH.interim / output, staged)
                staged.rename(upper)
                guard.record_publication(replay.PATH.interim / output)
            replay._prepare_generation(root, baseline)
            with replay._open_admission(root, identity):
                pass
            changed = upper / 'index.pt'
            original = changed.stat()
            changed.write_bytes(b'wrong bytes')
            os.utime(changed, ns=(original.st_atime_ns, original.st_mtime_ns))
            with self.assertRaisesRegex(replay.ReplayDifference, 'publication changed'):
                with replay._open_admission(root, identity):
                    pass

    def test_reconcile_a_staged_intent_interrupted_on_either_side_of_install(self):
        for installed, copied_up in product((False, True), repeat=2):
            with self.subTest(installed=installed, copied_up=copied_up), TemporaryDirectory() as folder:
                root = Path(folder)
                replay._prepare_generation(root, root / 'snapshot')
                part = Path('factor.feather')
                staged = root / 'data-upper' / 'staged'
                live = staged.with_name(part.name)
                staged.write_bytes(b'new factor')
                if copied_up:
                    live.write_bytes(b'original factor')
                identity = {'snapshot': 'old'}
                with (replay._open_admission(root, identity) as admission,
                      patch.object(replay.Checkpoint, '__init__', return_value=None)):
                    guard = replay._IsolatedCheckpoint(root, admission)
                    guard.record_publication(replay.PATH.data / part, staged)
                    if installed:
                        staged.rename(live)
                with replay._open_admission(root, identity) as admission:
                    rows = admission.execute('SELECT receipt, pending FROM publications').fetchall()
                    if installed:
                        self.assertEqual(len(rows), 1)
                        self.assertIsNone(rows[0][1])
                    else:
                        self.assertEqual(rows, [])
                        if copied_up:
                            self.assertEqual(live.read_bytes(), b'original factor')
                if installed:
                    live.unlink()
                    with self.assertRaisesRegex(replay.ReplayDifference, 'publication changed'):
                        with replay._open_admission(root, identity):
                            pass

    def test_resume_rejects_an_altered_bundle_with_an_unfinished_publication(self):
        for identical in (False, True):
            with self.subTest(identical=identical), TemporaryDirectory() as folder:
                root = Path(folder)
                replay._prepare_generation(root, root / 'snapshot')
                output, staged = (root / 'interim-upper' / name for name in ('live', 'publish.mmap'))
                staged.mkdir()
                values = staged / 'data.bin'
                values.write_bytes(b'verified')
                if identical:
                    output.mkdir()
                    (output / 'data.bin').write_bytes(b'verified')
                identity = {'snapshot': 'old'}
                with (patch.object(replay.PATH, 'interim', root / 'interim-upper'),
                      patch.object(replay.Checkpoint, '__init__', return_value=None)):
                    for _ in range(2):
                        with replay._open_admission(root, identity) as admission:
                            replay._IsolatedCheckpoint(root, admission).record_publication(output, staged)
                values.write_bytes(b'modified')
                with self.assertRaisesRegex(replay.ReplayDifference, 'staged bundle changed'):
                    with replay._open_admission(root, identity):
                        pass
                values.unlink()
                staged.rmdir()
                with self.assertRaisesRegex(replay.ReplayDifference, 'staged bundle is missing'):
                    with replay._open_admission(root, identity):
                        pass

    def test_overlay_inherited_directory_can_be_replaced_with_preserved_backup(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            live, staging, preserved = (root / name for name in ('live', 'staging', 'frozen-copy'))
            marker = root / 'publication.json'
            for target, value in ((live, b'old'), (staging, b'new'), (preserved, b'old')):
                target.mkdir()
                (target / 'array').write_bytes(value)
            rename = Path.rename

            def overlay_rename(source, target):
                if source == live:
                    raise OSError(EXDEV, 'inherited directory')
                return rename(source, target)

            with (isolated_mmap_publication(root, marker),
                  patch.object(Path, 'rename', autospec=True, side_effect=overlay_rename)):
                ArrayMemoryMap._publish(live, staging, preserved=preserved)
            self.assertEqual((live / 'array').read_bytes(), b'new')
            self.assertEqual((preserved / 'array').read_bytes(), b'old')
            self.assertFalse(marker.exists())

    def test_offline_audit_reads_isolated_row_conflicts_with_field_evidence(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'conflicts.sqlite'
            key = 'income/_whole_row/1/20231231/20240401'
            event = dict(key=key, kind='blocked', candidates=['left', 'right'], identity={'commit': 'test'},
                         factor='ev_earnings', rows=[{'_whole_fields': 'ebit|ebitda'}])
            db = sqlite3.connect(path)
            try:
                db.execute('CREATE TABLE events (id INTEGER PRIMARY KEY, body TEXT)')
                db.execute('INSERT INTO events VALUES (?,?)', (1, json.dumps(event)))
                db.commit()
            finally:
                db.close()
            before = path.read_bytes()
            audit = combine_archives([], [path])
            self.assertEqual(audit['keys'][key]['conflicting_fields'], ['ebit', 'ebitda'])
            self.assertEqual(audit['keys'][key]['journal'], [('left', 'right')])
            self.assertEqual(path.read_bytes(), before)

    def test_frozen_source_fingerprint_binds_contents_including_auxiliary_rows(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for table in ('income', 'balance', 'cashflow', 'indicator', 'disclosure'):
                part = root / table / '2024'
                part.mkdir(parents=True)
                (part / f'{table}.20241231.feather').write_bytes(b'frozen data')
            self.addCleanup(replay.financial_snapshot_digest.cache_clear)
            replay.financial_snapshot_digest.cache_clear()
            with patch.object(DB.DBPath, 'Parent', side_effect=lambda source, key: root / key):
                baseline = replay.financial_snapshot_digest()
                path = root / 'disclosure' / '2024' / 'disclosure.20241231.feather'
                path.write_bytes(b'later data!')
                self.assertEqual(replay.financial_snapshot_digest(), baseline)
                replay.financial_snapshot_digest.cache_clear()
                self.assertNotEqual(replay.financial_snapshot_digest(), baseline)

    def test_difference_and_universe_guard(self):
        with TemporaryDirectory() as work:
            path = Path(work)
            payload = {'differences': {'eps_accv': [{'from': 20240102, 'through': 20240106, 'securities': [1]}]}}
            (path / 'comparison.json').write_text(json.dumps(payload))
            with patch.dict('os.environ', {'LEARNDL_FINANCIAL_REPLAY_GENERATION': work}):
                original = pd.Series([1., 2.], index=[1, 2])
                replay.check_factor_difference('eps_accv', 20240104, original, pd.Series([2., 2.], index=[1, 2]))
                with self.assertRaisesRegex(replay.ReplayDifference, 'eps_accv/20240107'):
                    replay.check_factor_difference('eps_accv', 20240107, original, pd.Series([2., 2.], index=[1, 2]))
                payload = json.loads((path / 'failure-sample.json').read_text())
                self.assertEqual(payload['examples'][0]['old'], 1.)
                with self.assertRaisesRegex(replay.ReplayDifference, 'eps_accv/20240104'):
                    replay.check_factor_difference('eps_accv', 20240104, original, original.reindex([1, 2, 3]))

    def test_approved_listing_does_not_require_a_value_override(self):
        with TemporaryDirectory() as work:
            path = Path(work)
            (path / 'comparison.json').write_text(json.dumps({'differences': {}, 'universe': {'eps_accv/20240103': [2]}}))
            with patch.dict('os.environ', {'LEARNDL_FINANCIAL_REPLAY_GENERATION': work}):
                replay.check_factor_difference('eps_accv', 20240103, pd.Series([1.], index=[1]),
                                               pd.Series([1., 4.], index=[1, 2]))

    def test_policy_rejects_truthy_strings_for_cross_section_approval(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            policy = {'differences': {'eps_accv': [{'from': 20240101, 'through': 20240103,
                                                    'securities': [1], 'cross_section': 'false'}]}}
            (root / 'comparison.json').write_text(json.dumps(policy))
            with self.assertRaisesRegex(replay.ReplayDifference, 'JSON boolean'):
                replay._policy(root)

    def test_journal_approval_requires_candidate_set_and_interval(self):
        key = 'income/ebit/1/20231231/20240401'
        with TemporaryDirectory() as work:
            path = Path(work)
            (path / 'comparison.json').write_text(json.dumps({'differences': {}, 'protected': {
                key: [{'candidates': ['1.0', '2.0'], 'from': 20240401, 'through': 20240430}],
            }}))
            with patch.dict('os.environ', {'LEARNDL_FINANCIAL_REPLAY_GENERATION': work}):
                replay.check_pit_conflict(key, ('2.0', '1.0'), 'ebitev_ttm', 20240402)
                with self.assertRaisesRegex(replay.ReplayDifference, 'unreviewed PIT'):
                    replay.check_pit_conflict(key, ('1.0', '3.0'), 'ebitev_ttm', 20240402)
                with self.assertRaises(replay.ReplayDifference):
                    replay.check_pit_conflict(key, ('1.0', '2.0'), 'ebitev_ttm', 20240501)
