"""Compare the historical audit to scalar PIT reads and exercise fail-closed admission and delivery."""
from __future__ import annotations

from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from src.data.download.tushare.basic import financial_history as history
from src.data.loader import financial_pit
from src.data.loader.financial_pit import FinancialPIT, financial_pit_cache
from src.data.loader.financial_supplements import FinancialSupplements
from src.data.loader.financial_versions import FinancialVersions, source_row_digest
from src.ops import financial_pit_preflight as gate
from src.ops import financial_version_replay as replay
from src.ops.financial_pit_scan import audit_period
from src.ops.scheduling.data_maintenance import MaintenanceYield
from src.proj import PATH, Proj
from src.proj.db.io.vendor_versions import AVAILABLE_FROM, REPLACED_FROM

__all__ = []


class ScanTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.period = 20171231
        self.day = 20210421
        self.end = 20210430
        self.sources = {}
        base = FinancialVersions(PATH.resource / 'default_data/supplement/financial/versions.feather')
        self.entries = base.records.iloc[:0].copy()
        self.view = self._view()
        self.enterContext(patch.object(financial_pit, '_read', side_effect=lambda t, p: self.sources.get(t, pd.DataFrame())))

    def _view(self):
        path = self.root / 'versions.feather'
        self.entries.to_feather(path)
        return FinancialPIT(FinancialVersions(path), None)

    def _rows(self, code=688565):
        raw = pd.DataFrame([dict(secid=code, end_date=self.period, ts_code=f'{code}.SH', ann_date=self.day,
                                 f_ann_date=self.day, comp_type='1', report_type='1', update_flag=1,
                                 n_income_attr_p=25347827.93, assets_impair_loss=loss, ebit=ebit)
                            for loss, ebit in [(9793555.45, 29536441.64), (-9793555.45, 30236319.11)]])
        return raw

    def _compare(self, view: FinancialPIT):
        issues, _ = audit_period(view, 'income', self.period, self.end)
        with financial_pit_cache():
            for day in range(self.day - 1, self.end + 1):
                for general in (False, True):
                    mode = 'general' if general else 'standard'
                    _, peers = view.statement('income', self.period, day, general_only=general)
                    expected = {int(str(code)): sorted(source_row_digest(r) for r in frame.to_dict('records'))
                                for code, frame in peers.groupby('secid')}
                    actual = {i['secid']: sorted(i['candidates']) for i in issues if i['kind'] == 'conflict'
                              and i['from'] <= day <= i['through'] and mode in i['modes']}
                    self.assertEqual(actual, expected, (day, mode))
        return issues

    def test_old_problem_in_unrelated_field_general_only_ties_and_late_reappearance(self):
        rows = self._rows()
        other = self._rows(605289)
        special = other.iloc[[0]].assign(comp_type='2', update_flag=2)
        late = rows.iloc[[0]].assign(update_flag=2)
        late[AVAILABLE_FROM] = self.day + 2
        late[REPLACED_FROM] = self.day + 4
        self.sources['income'] = pd.concat([rows, other, special, late], ignore_index=True)
        issues = self._compare(self.view)
        self.assertEqual([(i['from'], i['through']) for i in issues if i['secid'] == 688565],
                         [(self.day, self.day + 1), (self.day + 4, self.end)])
        self.assertEqual([i['modes'] for i in issues if i['secid'] == 605289], [['general']])
        self.assertTrue(all(i['blocking'] and 'n_income_attr_p' not in i['fields'] for i in issues))

    def test_alias_and_preliminary_change_while_other_issuers_use_different_cutoffs(self):
        file = self.root / 'aliases.csv'
        file.write_text('old_code,new_code,list_date,source\n833819,920819,20210425,verified\n')
        supplements = FinancialSupplements(self.root, {}, issuers=file)
        view = FinancialPIT(self.view.versions, supplements)
        self.sources['income'] = pd.concat([
            self._rows().assign(secid=[833819, 920819]),
            self._rows(688395).assign(f_ann_date=20210423),
        ], ignore_index=True)
        self.sources['express'] = pd.DataFrame([{'secid': 688395, 'ann_date': 20210423, AVAILABLE_FROM: 20210424}])
        self.sources['disclosure'] = pd.DataFrame([{'secid': 688395, 'actual_date': 20210423, AVAILABLE_FROM: 20210428}])
        issues = self._compare(view)
        self.assertEqual({(i['secid'], i['from'], i['through']) for i in issues if i['kind'] == 'conflict'},
                         {(833819, self.day, 20210424), (920819, 20210425, self.end),
                          (688395, 20210423, 20210423), (688395, 20210428, self.end)})
        self.assertIn('missing', {r['kind'] for r in issues})

    def test_select_expiry_and_changed_candidates_restore_protection(self):
        rows = self._rows()
        digests = [source_row_digest(r) for r in rows.to_dict('records')]
        entry = rows.to_dict("records")[0] | dict(table='income', operation='select', status='confirmed',
                     eligible_from=20210424, eligible_until=20210428, published_date=self.day, available_date=self.day,
                     vendor_date=self.day, selected=digests[0], candidates='|'.join(digests), update_flag=99,
                     fields='ebit', evidence='fixture')
        self.entries = pd.DataFrame([entry])
        view = self._view()
        self.sources['income'] = rows
        issues = self._compare(view)
        self.assertEqual([(r['from'], r['through']) for r in issues], [(self.day, 20210423), (20210428, self.end)])
        self.sources['income'] = rows.assign(ebit=[0., 1.])
        self.assertIn('evidence', {i['kind'] for i in self._compare(view)})

    def test_bad_date_and_identical_duplicates_are_not_real_ties(self):
        rows = self._rows().iloc[[0]]
        self.sources['income'] = pd.concat([rows, rows, rows.assign(f_ann_date=20210230)], ignore_index=True)
        issues = self._compare(self.view)
        self.assertEqual([(r['kind'], r['blocking']) for r in issues], [('invalid_date', False)])

    def test_partition_continuation_retry_reuse_drift_and_corrupt_receipt(self):
        parts = [(self.period, t) for t in ('income', 'balance', 'cashflow', 'indicator')]
        revisions = {name: name for _, name in parts}
        self.enterContext(patch.object(gate, '_inventory', return_value=parts))
        self.enterContext(patch.object(gate, '_rules', return_value='rules'))
        self.enterContext(patch.object(gate, '_identity', side_effect=lambda v, r, t, p, d: revisions[t]))
        audit = self.enterContext(patch.object(gate, 'audit_period', return_value=([], {'intervals': 1})))

        def run():
            return gate.run_scan(self.root, self.view, self.end, progress=lambda *_: None)
        audit.side_effect = [([], {}), OSError('unavailable'), ([], {}), ([], {})]
        bad = run()
        self.assertEqual((bad['checked'], len(bad['errors']), gate.passed(bad)), (3, 1, False))
        audit.reset_mock(side_effect=True)
        self.assertTrue(gate.passed(run()))
        self.assertEqual(audit.call_count, 1)
        self.assertTrue(gate.passed(run()))
        self.assertEqual(audit.call_count, 1)
        revisions['income'] += '1'
        (self.root / 'parts' / 'cashflow-20171231.json').write_bytes(b'{}')
        self.assertTrue(gate.passed(run()))
        self.assertEqual(audit.call_count, 3)
        with patch.object(gate, '_inventory', return_value=parts[1:]):
            shrunk = run()
        self.assertFalse(gate.passed(shrunk))
        self.assertIn('Previously scanned partition missing', [r['error'] for r in shrunk['errors']])

        def drift(done, total, item):
            if item == 'summary':
                revisions['balance'] += 'changed'
        self.assertFalse(gate.passed(gate.run_scan(self.root, self.view, self.end, progress=drift)))
        revisions['indicator'] += '2'
        audit.side_effect = MaintenanceYield('priority')
        with self.assertRaises(MaintenanceYield):
            run()

    def test_clearance_bound_to_live_input_and_complete_report(self):
        scope = {'through': self.end, 'versions': 'v1'}
        report = dict(through=self.end, identity='example', issues=[], errors=[], partitions=4, checked=4)
        payload = json.dumps(report).encode()
        proof = dict(scope=scope, report=sha256(payload).hexdigest(), disclosures=sha256(b'[]').hexdigest())
        (self.root / 'report.json').write_bytes(payload)
        (self.root / 'disclosures.json').write_bytes(b'[]')
        (self.root / 'reviewed-input').write_text('request' + sha256(payload).hexdigest())
        self.assertFalse(replay._confirmed_report(self.root, 'request'))
        (self.root / 'clearance.json').write_text(json.dumps(proof))
        self.assertTrue(replay._confirmed_report(self.root, 'request'))
        self.assertFalse(replay._confirmed_report(self.root, 'changed'))
        self.assertEqual(replay._scan_approval(self.root, scope), 'example')
        with self.assertRaises(replay.ReplayDifference):
            replay._scan_approval(self.root, dict(scope, versions='v2'))
        report['issues'] = [{'blocking': True}]
        (self.root / 'report.json').write_text(json.dumps(report))
        with self.assertRaises(replay.ReplayDifference):
            replay._scan_approval(self.root, scope)

    def test_archived_pause_is_never_resumed_by_diagnostics(self):
        root = self.root / 'financial_version_replays/v4'
        root.mkdir(parents=True)
        for name in ('paused.json', 'focus-v4', 'comparison.json'):
            (root / name).write_text('{}')
        guard = Mock()
        with (patch.object(replay, 'PATH', SimpleNamespace(lc_machine=self.root)),
              patch.object(replay, 'baseline_ready', return_value=True), patch.object(replay, '_launch') as launch):
            self.assertEqual(replay.run_managed(guard, 0.)[0], 'paused')
            launch.assert_called_once_with(root, self.root / 'financial_version_snapshots/v4', guard, scan_only=True)
            self.assertEqual((root / 'paused.json').read_text(), '{}')

    def test_daily_initial_ties_dedup_and_same_day_change_survive_earlier_delivery(self):
        scan = Mock(return_value=(b'evidence', True))
        rows = self._rows()
        with (patch.object(history, '_root', return_value=self.root), patch.object(Proj.email_attachments, 'append'),
              patch.object(history, 'output_lock', return_value=nullcontext())):
            for i in range(2):
                with history.daily_revision_report(self.end, scan=scan, notification_id=str(i), retained=lambda *_: True):
                    old = rows if i else pd.DataFrame()
                    new = rows.assign(ebit=[1., 2.]) if i else rows
                    history.record_pit_change('income', self.period, old, new)
                    history.record_pit_change('income', self.period, new, new)
                self.assertEqual(scan.call_count, i + 1)
                scan.assert_called_with(self.end, {('income', self.period): {688565}})
            with history.daily_revision_report(self.end, scan=scan, notification_id='retry', retained=lambda *_: True):
                pass
            self.assertEqual(scan.call_count, 2)

    def test_daily_late_visibility_retains_future_check_without_redownload(self):
        scan = Mock(return_value=(None, True))
        rows = self._rows()
        with patch.object(history, '_root', return_value=self.root):
            with history.daily_revision_report(self.day, scan=scan):
                published = rows.assign(**{AVAILABLE_FROM: self.day + 1, REPLACED_FROM: self.day + 2})
                history.record_pit_change('income', self.period, pd.DataFrame(), rows, published=published)
            for day in (self.day + 1, self.day + 2, self.day + 3):
                with history.daily_revision_report(day, scan=scan):
                    pass
        self.assertEqual([call.args[0] for call in scan.call_args_list], [self.day, self.day + 1, self.day + 2])

    def test_general_only_loss_is_diagnostic(self):
        prior = self._rows().iloc[[0]].assign(**{REPLACED_FROM: 20210425})
        newer = self._rows().iloc[[0]].assign(f_ann_date=20210425, comp_type='2')
        self.sources['income'] = pd.concat([prior, newer], ignore_index=True)
        missing, = self._compare(self.view)
        self.assertEqual((missing['kind'], missing['modes'], missing['blocking']), ('missing', ['general'], False))

    def test_unreviewed_scan_is_delivered_before_any_real_generation_exists(self):
        root, baseline = self.root / 'v4', self.root / 'baseline'
        root.mkdir()
        baseline.mkdir()
        (root / 'comparison.json').write_text('{}')
        (baseline / 'snapshot-id').write_text('fixture')
        outputs: list[Path] = []

        def simulate(work, source, checkout, exe, *, scan_output=None):
            self.assertNotEqual(root, work)
            self.assertEqual(scan_output, root / 'pit-scan')
            assert scan_output is not None
            outputs.append(work)
            report = dict(through=self.end, identity='test', issues=[{'blocking': True}],
                          errors=[], checked=1, partitions=1)
            (scan_output / 'report.json').write_text(json.dumps(report))
            return ['test-scan']

        with (patch('src.ops.version_patch.business_lease', return_value=nullcontext()),
              patch('src.ops.version_patch.git', side_effect=lambda _, cmd, *args: b'123' if cmd == 'rev-parse' else b''),
              patch.object(replay, 'preflight', return_value='test'), patch.object(replay, 'tarfile'),
              patch.object(replay.subprocess, 'run'), patch.object(replay, '_isolated_command', side_effect=simulate),
              patch.object(replay, '_coordinate', return_value=0) as execute,
              patch('src.ops.financial_pit_report.deliver_scan') as send):
            with self.assertRaisesRegex(replay.ReplayDifference, 'unresolved intervals'):
                replay._launch(root, baseline, Mock())
            self.assertEqual(execute.call_count, 1)
            send.assert_called_once_with(root / 'pit-scan')
            self.assertFalse((root / 'admission.sqlite').exists())
            self.assertFalse((root / 'generation.json').exists())
            pause = (root / 'paused.json').read_bytes()
            replay._launch(root, baseline, Mock(), scan_only=True)
            self.assertEqual(execute.call_count, 1)
            self.assertFalse(outputs[0].exists())
            self.assertEqual(pause, (root / 'paused.json').read_bytes())

    def test_daily_issuer_subset_and_failed_attachment_are_retried(self):
        scan = Mock(side_effect=[OSError('offline'), (b'recovered', True)])
        rows = self._rows()
        with (patch.object(history, '_root', return_value=self.root),
              patch.object(Proj.email_attachments, 'append') as attach):
            with history.daily_revision_report(self.day, scan=scan):
                history.record_pit_change('income', self.period, pd.DataFrame(), rows)
            attach.assert_not_called()
            with history.daily_revision_report(self.end, scan=scan):
                pass
            self.assertEqual(attach.call_args.args[0].read_bytes(), b'recovered')
            scan.assert_called_with(self.end, {('income', self.period): {688565}})
