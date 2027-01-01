"""Exercise pause identity, one-day listing batches and isolated v4 review receipts."""
from __future__ import annotations

from contextlib import closing, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data.loader import DATAVENDOR
from src.ops import financial_listing_recovery as recovery
from src.ops import financial_replay_review as review, financial_version_replay as replay
from src.ops.maintenance_jobs import financial_archive
from src.ops.nightly_factor_repair import Repair
from src.proj import DB
from src.res.factor.calculator import FactorCalculator

__all__ = []

_DAY = 20250710
_CODE = 301630
_PAUSE = b'{"code":1,"at":1234567890}'
_STAGE = recovery._STAGE


class ListingRecoveryTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict('os.environ', {recovery.REPLAY_GENERATION_ENV: str(self.root)}))
        raw = json.dumps(dict(differences={}, numeric_review='before_acceptance')).encode()
        (self.root / 'comparison.json').write_bytes(raw)
        (self.root / 'paused.json').write_bytes(_PAUSE)
        scope = dict(policy=sha256(raw).hexdigest(), commit=recovery._COMMIT, source='frozen')
        self.db = self.enterContext(replay._open_admission(self.root, scope))
        self.enterContext(patch.object(replay._IsolatedCheckpoint, '__call__'))
        self.guard = replay._IsolatedCheckpoint(self.root, self.db)
        review.begin_review(self.guard)
        self.work = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.book = Repair(self.work, self.guard, 0, revision=_STAGE, scoped=True)
        self.book.mark('values', f'finished/{_DAY}', False)
        self.book.mark('writes', 'older/20241231', {'sentinel': 1})
        names = ['finished', 'trigger', 'second', 'unchanged']
        manifest = dict(groups={'values': names}, values={n: [_DAY, 20250711] for n in names})
        self.work.execute('INSERT INTO checkpoints VALUES (?,?,?)',
                          (f'{recovery.REVIEWED_REPLAY}_inventory/scope', 'manifest', json.dumps(manifest)))
        self.description = pd.DataFrame(dict(secid=[_CODE], list_dt=[_DAY], delist_dt=[99991231], exchange_name=['SZSE']))
        self.quotes = pd.DataFrame(dict(secid=[_CODE], close=[20.]))
        self.enterContext(patch.object(DB, 'load', side_effect=lambda src, *a, **kw:
                                       self.description if src == 'information' else self.quotes))
        self.enterContext(patch.object(DATAVENDOR, 'secid', side_effect=lambda day: np.array(
            [1, _CODE] if day >= _DAY else [1])))
        self.enterContext(patch.object(DATAVENDOR, 'clear_all'))
        self.enterContext(patch.object(financial_archive, 'replay_conflict_archive', return_value=nullcontext()))
        self.enterContext(patch.object(replay, '_upper_path', side_effect=lambda path: 'upper-' + path.name))
        self.enterContext(patch('src.ops.nightly_maintenance.disk_reserve_gib', return_value=0))
        self.factors: dict[str, Mock] = {}
        for name in names:
            factor = Mock(db_src='stock_factor', db_key=name, meta_type='stock')
            factor.target_path.return_value = self.root / name
            factor.target_path.return_value.write_bytes(b'old')
            original = pd.DataFrame({'secid': [1], name: [5.]})
            factor.return_value = pd.DataFrame({'secid': [1, _CODE], name:
                                                [2., 1.] if name == 'trigger' else [5., np.nan]})
            factor.load_factor.return_value = factor.return_value if name == 'unchanged' else original
            factor.validate_value.side_effect = lambda df, *a, **kw: df
            self.factors[name] = factor
        self.enterContext(patch.object(FactorCalculator, 'get', side_effect=self.factors.__getitem__))
        self.published: list[str] = []
        self.enterContext(patch.object(Repair, 'publish', side_effect=self.publish))

    def publish(self, frame, src, name, day, *, guard):
        path = self.root / name
        staged = self.root / 'temporary'
        staged.write_bytes(b'new')
        self.guard.record_publication(path, staged)
        staged.replace(path)
        (self.root / ('upper-' + name)).write_bytes(path.read_bytes())
        self.guard.record_publication(path)
        self.factors[name].load_factor.return_value = frame
        self.published.append(name)

    def recover(self):
        recovery._recover(self.root, self.db, self.work, 'trigger', _DAY, _PAUSE)

    def test_same_day_only_existing_progress_and_separate_numerical_review(self):
        self.recover()
        self.assertEqual(self.published, ['second', 'trigger'])
        self.assertEqual(self.book.read('writes', 'older/20241231'), {'sentinel': 1})
        self.assertIs(self.book.read('values', f'finished/{_DAY}'), False)
        self.factors['finished'].load_factor.assert_not_called()
        self.assertEqual(recovery._pending(self.work)[_DAY], ['unchanged'])
        self.assertEqual(len(recovery._pending(self.work)[20250711]), 4)
        self.assertEqual(self.db.execute('SELECT factor FROM universe_additions').fetchall(), [('second',)])
        deltas = self.db.execute('SELECT secid,old_value,new_value FROM value_changes ORDER BY secid')
        self.assertEqual(deltas.fetchall(), [(1, 5., 2.), (_CODE, None, 1.)])
        proof = json.loads((self.root / f'reviewed-universe-trigger-{_DAY}.json').read_bytes())
        self.assertEqual(proof['matched_value_changes'], 1)
        self.assertTrue(proof['securities'][0]['direct_recalculation_verified'])
        self.assertFalse((self.root / 'value-approvals.json').exists())
        with self.assertRaisesRegex(replay.ReplayDifference, 'outside pending'):
            self.recover()
        with self.assertRaisesRegex(replay.ReplayDifference, 'pending'):
            review.require_review(self.guard)

    def test_preview_and_removal_or_duplicate_never_publish(self):
        old = self.factors['second'].load_factor
        old.return_value = pd.DataFrame({'secid': [1, 9]})
        self.assertEqual(recovery._scan(_DAY, ['second'], False), {'second': (_CODE,)})
        with self.assertRaisesRegex(replay.ReplayDifference, 'removed'):
            self.recover()
        for invalid in ([1, 1], [1, None]):
            old.return_value = pd.DataFrame({'secid': invalid})
            with self.assertRaises(replay.ReplayDifference):
                self.recover()
        self.assertFalse(self.published)

    def test_missing_quote_and_old_listing_reject_entire_batch(self):
        self.quotes['close'] = np.nan
        with self.assertRaisesRegex(replay.ReplayDifference, 'quote'):
            self.recover()
        self.description['list_dt'] = 20250701
        with self.assertRaisesRegex(replay.ReplayDifference, 'recent'):
            self.recover()
        self.assertFalse(self.published)

    def test_nonempty_recalculation_disagrees_before_any_write(self):
        factor = self.factors['trigger']
        factor.side_effect = [factor.return_value, factor.return_value.assign(trigger=[2., 3.])]
        with self.assertRaises(AssertionError):
            self.recover()
        self.assertFalse(self.published)
        self.assertEqual(self.db.execute('SELECT count(*) FROM value_batches').fetchone(), (0,))

    def test_yield_resume_preserves_completed_sibling(self):
        def interrupt(frame, src, name, day, *, guard):
            self.publish(frame, src, name, day, guard=guard)
            (self.root / 'yield').touch()
        with (patch.object(Repair, 'publish', side_effect=interrupt), self.assertRaises(recovery.MaintenanceYield)):
            self.recover()
        self.assertEqual(self.published, ['second'])
        self.assertEqual(recovery._pause(self.root), _PAUSE)
        (self.root / 'yield').unlink()
        self.recover()
        self.assertEqual(self.published, ['second', 'trigger'])

    def test_protect_prior_intent_and_manual_hold(self):
        self.book.mark('writes', f'trigger/{_DAY}', {'file': 'interrupted'})
        with self.assertRaisesRegex(replay.ReplayDifference, 'Prior evidence'):
            self.recover()
        (self.root / 'paused.json').write_text('{"code":1,"at":111,"operator_hold":true}')
        with self.assertRaisesRegex(replay.ReplayDifference, 'Manual hold'):
            self.recover()
        self.assertFalse(self.published)

    def test_exact_failure_required(self):
        line = f'{recovery._ERROR} Financial replay universe changed at trigger/{_DAY}'
        self.assertEqual(recovery._trigger(line), ('trigger', _DAY))
        for log in ('', line + '\n' + line, line.replace('universe', 'value')):
            with self.assertRaises(replay.ReplayDifference):
                recovery._trigger(log)

    def test_second_trading_day_is_not_a_general_exception(self):
        self.description['list_dt'] = 20250709
        with patch.object(DATAVENDOR, 'secid', side_effect=lambda day: np.array(
                [1, _CODE] if day >= 20250709 else [1])), self.assertRaisesRegex(ValueError, 'unexplained'):
            self.recover()
        self.assertFalse(self.published)

    def test_missing_completion_after_replace_blocks_even_on_now_aligned_grid(self):
        self.book.mark('writes', f'unchanged/{_DAY}', {'listed': {str(_CODE): _DAY}})
        with self.assertRaisesRegex(replay.ReplayDifference, 'Prior evidence'):
            self.recover()
        self.assertFalse(self.published)

    def test_coverage_recalculation_requires_the_frozen_report(self):
        members = [recovery._Member(secid=_CODE, list_date=_DAY, exchange='SZSE',
                                    first_day_quote=True, value=1., direct_recalculation_verified=True)]
        reports = pd.DataFrame(dict(secid=[_CODE], report_date=[20250709], org_name=['org']))
        events = pd.DataFrame(dict(anndt=[1], secid=[_CODE], date=[20250709])).set_index(['secid', 'date'])
        with (patch.object(DATAVENDOR.ANALYST, 'get_trailing_reports', return_value=reports),
              patch.object(DATAVENDOR.IS, 'get_ann_calendar', return_value=events)):
            recovery._check_sources('cov_inst_12m_anndt', _DAY, members)
            self.assertEqual(members[0].get('eligible_reports'), 1)
            events['anndt'] = 0
            with self.assertRaisesRegex(replay.ReplayDifference, 'coverage'):
                recovery._check_sources('cov_inst_12m_anndt', _DAY, members)

    def test_overlay_drift_is_detected_before_recovery(self):
        scope = replay._frozen_admission(self.db)
        scope.update(pit_scan='approved', inputs='frozen', versions='versions', through=_DAY,
                     indicator_import='indicator', st_source='st')
        self.db.execute('UPDATE frozen SET scope=?', (json.dumps(scope),))
        digest = review._digest(scope)
        self.db.execute('UPDATE value_review SET scope=?', (digest,))
        (self.root / 'value-review-scope').write_text(digest)
        self.db.execute("INSERT INTO publications VALUES ('lost', '{}', NULL)")
        with (patch.object(recovery, '_SCOPE', digest),
              patch.object(replay, '_scan_approval', return_value='approved'),
              patch.object(replay, '_verify_indicator_import', return_value='indicator'),
              patch.object(recovery.CALENDAR, 'updated', return_value=_DAY),
              patch('src.ops.factor_replay_worker.replay_identity', return_value=Mock(
                  dirty=False, inputs='frozen', commit=recovery._COMMIT)),
              patch('src.data.loader.financial_versions.active_financial_versions', return_value=Mock(digest='versions')),
              patch('src.data.util.st_history.STHistory.load') as history):
            history.return_value.fingerprint.return_value = 'st'
            with self.assertRaisesRegex(replay.ReplayDifference, 'publication changed'):
                recovery._verify(self.root, self.db)
        self.assertFalse(self.published)

    def test_host_archives_only_after_confirmed_handoff_and_verified_trigger(self):
        from src.shared import file_ops

        if not hasattr(file_ops, 'move_no_replace'):
            self.skipTest('Host-only launcher, unavailable in historical checkout')
        self.enterContext(patch.object(recovery.portalocker, 'Lock', return_value=nullcontext()))
        journal = f'{recovery._ERROR} Financial replay universe changed at trigger/{_DAY}'
        self.enterContext(patch('src.ops.patch_admission.business_lease', return_value=nullcontext()))
        self.enterContext(patch('src.ops.scheduling.config.runtime_dir', return_value=self.root))
        self.enterContext(patch('src.ops.patch_ledger.git', side_effect=lambda _, command, *a:
                                b'head' if command == 'rev-parse' else b''))
        self.enterContext(patch('src.ops.scheduling.autofix_sandbox.preflight', return_value='bwrap'))
        self.enterContext(patch.object(recovery.subprocess, 'check_output', return_value=journal))
        self.enterContext(patch.object(replay, '_stage_checkout'))
        self.enterContext(patch.object(replay, '_generation_commit', return_value=recovery._COMMIT))
        self.enterContext(patch.object(replay, '_scan_request', return_value='request'))
        confirmed = self.enterContext(patch.object(replay, '_confirmed_report', return_value=False))
        self.enterContext(patch.object(replay, '_isolated_command', return_value=[
            'bwrap', '--', 'python', '-B', '-m', 'src.ops.financial_version_replay']))
        runner = self.enterContext(patch.object(replay, '_coordinate', return_value=0))
        with self.assertRaisesRegex(replay.ReplayDifference, 'handoff'):
            recovery._launch(self.root, self.root, True)
        runner.assert_not_called()
        confirmed.return_value = True
        self.assertEqual(recovery._launch(self.root, self.root, False), 0)
        command = runner.call_args.args[2]
        self.assertEqual(command[command.index('--') + 1:][:3], ['python', '-B', '-c'])
        self.assertEqual(command[-1], 'preview')
        runner.return_value = 1
        self.assertEqual(recovery._launch(self.root, self.root, True), 1)
        self.assertEqual(recovery._pause(self.root), _PAUSE)
        runner.return_value = 0
        proof = self.root / f'reviewed-universe-trigger-{_DAY}.json'
        proof.write_text(json.dumps(dict(status='prepared')))
        with self.assertRaisesRegex(replay.ReplayDifference, 'trigger receipt'):
            recovery._launch(self.root, self.root, True)
        self.assertEqual(recovery._pause(self.root), _PAUSE)
        proof.unlink()
        self.recover()
        self.assertEqual(recovery._launch(self.root, self.root, True), 0)
        self.assertEqual((self.root / f'paused-trigger-{_DAY}.json').read_bytes(), _PAUSE)

    def test_completed_sibling_requires_both_writes_and_publications(self):
        self.book.mark('values', f'finished/{_DAY}', True)
        with self.assertRaisesRegex(replay.ReplayDifference, 'sibling'):
            self.recover()
        self.book.mark('writes', f'finished/{_DAY}', {'filled': 1})
        with self.assertRaisesRegex(replay.ReplayDifference, 'sibling'):
            self.recover()
        self.assertFalse(self.published)

    def test_null_addition_cannot_change_dtype_at_final_acceptance(self):
        factor = self.factors['second']
        factor.load_factor.return_value = pd.DataFrame({'secid': [1], 'second': [5]})
        with self.assertRaisesRegex(replay.ReplayDifference, 'dtype'):
            self.recover()
        self.assertFalse(self.published)

    def test_priority_yield_during_snapshot_keeps_whole_date_pending(self):
        from collections.abc import Callable
        from contextlib import contextmanager

        @contextmanager
        def interrupt(checkpoint: Callable[[], None]):
            (self.root / 'yield').touch()
            checkpoint()
            yield

        with (patch('src.data.loader.pit_windows.replay_windows', new=interrupt),
              self.assertRaises(recovery.MaintenanceYield)):
            self.recover()
        self.assertFalse(self.published)
        self.assertEqual(recovery._pause(self.root), _PAUSE)
        self.assertIn('trigger', recovery._pending(self.work)[_DAY])

    def test_orphan_roster_receipt_blocks_all_pending_writes(self):
        self.db.execute('CREATE TABLE universe_additions (factor TEXT, day INTEGER, receipt TEXT)')
        self.db.execute('INSERT INTO universe_additions VALUES (?,?,?)', ('trigger', _DAY, '{}'))
        with self.assertRaisesRegex(replay.ReplayDifference, 'Prior evidence'):
            self.recover()
        self.assertFalse(self.published)

    def test_lost_sibling_audit_or_numerical_rows_block_release(self):
        self.recover()
        file = self.root / f'reviewed-universe-second-{_DAY}.json'
        saved = file.read_bytes()
        file.unlink()
        with self.assertRaisesRegex(replay.ReplayDifference, 'listing evidence'):
            recovery._completed_day(self.root, self.db, self.work, _DAY)
        file.write_bytes(saved)
        self.db.execute('DELETE FROM value_changes WHERE secid=?', (_CODE,))
        with self.assertRaisesRegex(replay.ReplayDifference, 'Numerical sibling'):
            recovery._completed_day(self.root, self.db, self.work, _DAY)
