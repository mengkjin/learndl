"""Compare the historical audit to scalar PIT reads and exercise fail-closed admission and delivery."""
from __future__ import annotations

from contextlib import nullcontext
import gzip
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
from src.ops.version_patch import git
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

        def scoped_reader(ids, table, period):
            self.assertEqual(ids, {833819, 920819})
            rows = self.sources.get(table, pd.DataFrame())
            return rows if rows.empty else rows.loc[rows.secid.isin(ids)].reset_index(drop=True)

        with (patch.object(financial_pit, '_read_daily', side_effect=scoped_reader) as read,
              patch.object(gate, 'FinancialPIT', side_effect=[view, view]),
              patch.object(gate, '_rules', return_value='same'), patch.object(gate, '_identity', return_value='same'),
              patch.object(gate, 'Logger')):
            payload, complete = gate.daily_scan(self.end, {('income', self.period): {833819}})
            self.assertTrue(complete)
            assert payload is not None
            self.assertTrue(read.called)
            scoped = json.loads(gzip.decompress(payload))['issues']
            self.assertEqual([(i['secid'], i['from'], i['through']) for i in scoped if i['kind'] == 'conflict'],
                             [(833819, self.day, 20210424), (920819, 20210425, self.end)])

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

    def test_dates_shared_across_reviews_keep_receipts_and_errors_in_record_order(self):
        entries = []
        sources = []
        for code in (688565, 605289):
            rows = self._rows(code)
            sources.append(rows)
            digests = [source_row_digest(row) for row in rows.to_dict('records')]
            entries.append(rows.to_dict('records')[0] | dict(
                table='income', operation='select', status='confirmed', eligible_from=20210424,
                eligible_until=20210428, published_date=self.day, available_date=self.day,
                vendor_date=self.day, selected=digests[0], candidates='|'.join(digests), update_flag=99,
                fields='ebit', evidence='fixture'))
        self.entries = pd.DataFrame(entries)
        self.sources['income'] = pd.concat(sources, ignore_index=True)
        view = self._view()
        checks = []
        calls = []
        observe = FinancialPIT.observations

        def observing(self, table, period, asof, *, include_superseded=False):
            if not include_superseded:
                calls.append((table, period, asof))
            return observe(self, table, period, asof, include_superseded=include_superseded)

        with patch.object(FinancialPIT, 'observations', observing), financial_pit_cache():
            receipts = replay.verify_disclosure_boundaries(view, records=entries, progress=checks.append)
        self.assertEqual(calls, [('income', self.period, day) for day in (20210423, 20210424, 20210428)])
        self.assertEqual(len(checks), 3)
        self.assertEqual([r['key'][0] for r in receipts], [688565, 605289])
        self.assertTrue(all(r['before'] == 20210423 and r['eligible_until'] == 20210428 for r in receipts))

        errors = []
        bad = [dict(entry, ebit=123.) for entry in entries]
        self.assertEqual(replay.verify_disclosure_boundaries(
            view, records=bad, on_error=lambda entry, exc: errors.append((entry['secid'], str(exc)))), [])
        self.assertEqual([code for code, _ in errors], [688565, 605289])
        self.assertTrue(all('Reviewed field differs' in message for _, message in errors))
        with patch.object(FinancialPIT, 'observations', side_effect=MaintenanceYield('priority')):
            with self.assertRaises(MaintenanceYield):
                replay.verify_disclosure_boundaries(view, records=entries, on_error=Mock())

    def test_quarantine_checks_share_all_dates_and_only_reject_the_wrong_digest(self):
        source = Mock(supplements=None)
        source.dates.return_value = {20210422, 20210423}
        records = [dict(table='indicator', secid=code, end_date=self.period, vendor_date=self.day,
                        eligible_from=20210424, available_date=20210424, operation='exclude', candidates='bad')
                   for code in (688565, 605289)]

        def visible(table, period, at):
            return pd.DataFrame({'_version_issuer': [688565, 605289], '_vendor_day': [self.day, self.day],
                                 '_vendor_digest': ['bad' if at == 20210422 else 'new', 'new']})

        chosen = pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=['secid', 'end_date']))
        chosen.attrs['applied_versions'] = {(entry['secid'], self.period, self.day, 20210424) for entry in records}
        source.observations.side_effect = visible
        source.select_observations.return_value = chosen, None
        errors = []
        receipts = replay.verify_disclosure_boundaries(
            source, records=records, on_error=lambda entry, exc: errors.append((entry['secid'], str(exc))))
        self.assertEqual([c.args[-1] for c in source.observations.call_args_list],
                         [20210421, 20210422, 20210423, 20210424])
        source.dates.assert_called_once()
        self.assertEqual(source.select_observations.call_count, 2)
        self.assertEqual([r['key'][0] for r in receipts], [605289])
        self.assertEqual(len(errors), 1)
        self.assertIn('20210422', errors[0][1])

        # A failed shared read must not conceal an earlier-priority effective-day failure.
        def broken(table, period, at):
            if at in (20210423, 20210424):
                raise ValueError(f'failed on {at}')
            return visible(table, period, at)

        source.observations.side_effect = broken
        errors.clear()
        self.assertEqual(replay.verify_disclosure_boundaries(
            source, records=records, on_error=lambda entry, exc: errors.append((entry['secid'], str(exc)))), [])
        self.assertEqual(errors, [(688565, 'failed on 20210424'), (605289, 'failed on 20210424')])

    def test_confirmed_financial_template_limits_general_reads_only_while_active(self):
        rows = self._rows().assign(comp_type=['2', '1'])
        older = rows.iloc[[1]].assign(f_ann_date=self.day-1)
        history = pd.concat([rows, older], ignore_index=True)
        digests = [source_row_digest(row) for row in history.to_dict('records')]
        entry = rows.to_dict('records')[0] | dict(
            table='income', operation='select', status='confirmed', eligible_from=self.day+1,
            eligible_until=self.day+4, published_date=self.day, available_date=self.day+1,
            vendor_date=self.day, selected=digests[0], candidates='|'.join(digests), update_flag=99,
            fields='comp_type|ebit|assets_impair_loss', evidence='fixture', exclude_general=True)
        self.entries = pd.DataFrame([entry])
        self.sources['income'] = pd.concat([history, self._rows(605289).iloc[[0]]], ignore_index=True)
        view = self._view()
        key = 688565, self.period
        for offset in range(5):
            general, _ = view.statement('income', self.period, self.day+offset, general_only=True)
            self.assertEqual(key in general.index, offset in (0, 4))
            self.assertIn((605289, self.period), general.index)
        selected, _ = view.statement('income', self.period, self.day+1)
        self.assertEqual(selected.at[key, 'comp_type'], '2')
        self.assertTrue(any(i['kind'] == 'missing' and not i['blocking'] for i in self._compare(view)))
        revised = rows.iloc[[1]].assign(f_ann_date=self.day+2, ebit=98.)
        self.sources['income'] = pd.concat([history, revised], ignore_index=True)
        for mode in (False, True):
            selected, _ = view.statement('income', self.period, self.day+2, general_only=mode)
            self.assertEqual(selected.at[key, 'ebit'], 98.)
        self.sources['income'] = history.assign(ebit=1.)
        self.assertIn(key, view.statement('income', self.period, self.day+1, general_only=True)[0].index)
        self.assertTrue(any(i['kind'] == 'evidence' for i in self._compare(view)))
        self.sources['income'] = history
        self.entries = pd.DataFrame([entry | dict(exclude_general=False)])
        self.assertIn(key, self._view().statement('income', self.period, self.day+1, general_only=True)[0].index)
        for change in [dict(status='provisional'), dict(comp_type='1'), dict(fields='ebit')]:
            self.entries = pd.DataFrame([entry | change])
            with self.assertRaisesRegex(ValueError, 'general-company exclusion'):
                self._view()

    def test_disclosure_day_financial_templates_are_version_specific(self):
        for table, code, period, day, template in [
            ('income', 600927, 20181231, 20211109, '2'), ('income', 600927, 20201231, 20211109, '2'),
            ('cashflow', 600927, 20181231, 20211109, '2'), ('cashflow', 600927, 20201231, 20211109, '2'),
            ('income', 712, 20260630, 20260817, '4'), ('income', 600621, 20260630, 20260827, '4'),
            ('income', 600927, 20260630, 20260826, '7'), ('income', 2961, 20260630, 20260828, '7'),
            ('cashflow', 600621, 20260630, 20260827, '4'), ('cashflow', 600927, 20260630, 20260826, '7'),
        ]:
            self.period = period
            self.day = day
            rows = self._rows(code).assign(comp_type=[template, '1'])
            digests = [source_row_digest(row) for row in rows.to_dict('records')]
            fields = ['comp_type', 'ebit', 'assets_impair_loss']
            combine = code == 2961 or (template == '2' and table == 'cashflow')
            entry = rows.to_dict('records')[0] | dict(
                table=table, operation='combine' if combine else 'select', status='confirmed',
                eligible_from=day+1, published_date=day, available_date=day+1, vendor_date=day,
                selected=json.dumps(dict.fromkeys(fields, digests[0])) if combine else digests[0],
                candidates='|'.join(digests), update_flag=99, fields='|'.join(fields),
                evidence='fixture', exclude_general=True)
            self.entries = pd.DataFrame([entry])
            self.sources[table] = rows
            view = self._view()
            key = code, self.period
            self.assertNotIn(key, view.statement(table, self.period, day, general_only=True)[0].index)
            self.assertFalse(view.statement(table, self.period, day)[1].empty)
            self.sources[table] = rows.assign(ebit=1.)
            self.assertIn(key, view.statement(table, self.period, day, general_only=True)[0].index)
            self.sources[table] = rows
            standard, _ = view.statement(table, self.period, day+1)
            self.assertEqual(standard.at[key, 'comp_type'], template)
            self.assertNotIn(key, view.statement(table, self.period, day+1, general_only=True)[0].index)
            later = rows.iloc[[1]].assign(f_ann_date=day+2, ebit=98.)
            self.sources[table] = pd.concat([rows, later], ignore_index=True)
            for general in (False, True):
                result, _ = view.statement(table, self.period, day+2, general_only=general)
                self.assertEqual(result.at[key, 'ebit'], 98.)
            if template == '2':
                self.entries = pd.DataFrame([entry | dict(end_date=20171231)])
                self.sources[table] = rows.assign(end_date=20171231)
                self.assertIn((code, 20171231), self._view().statement(table, 20171231, day, general_only=True)[0].index)
                continue
            for change in [dict(secid=688565), dict(end_date=20250630), dict(vendor_date=day-1),
                           dict(comp_type='7' if template == '4' else '4'), dict(table='balance'),
                           dict(report_type='2'), dict(status='provisional')]:
                self.entries = pd.DataFrame([entry | change])
                with self.assertRaisesRegex(ValueError, 'general-company exclusion'):
                    self._view()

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
            (root / 'admission.sqlite').touch()
            launch.reset_mock()
            self.assertEqual(replay.run_managed(guard, 0.)[0], 'paused')
            launch.assert_not_called()

    def test_upgrade_pins_original_checkout_for_scan_and_admitted_factor_resume(self):
        repo = self.root / 'repo'
        repo.mkdir()
        git(repo, 'init', '--quiet')
        for name in replay._CODE_DIRS:
            (repo / name).mkdir()
            (repo / name / 'version').write_text('original')

        def commit():
            git(repo, 'add', '.')
            git(repo, '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                'commit', '--no-gpg-sign', '-qm', 'fixture')
            return git(repo, 'rev-parse', 'HEAD').decode().strip()

        original = commit()
        (repo / 'src/version').write_text('new')
        head = commit()
        self.enterContext(patch.object(replay.PATH, 'main', repo))
        root = self.root / 'v4'
        scan = root / 'pit-scan'
        scan.mkdir(parents=True)
        baseline = self.root / 'baseline'
        baseline.mkdir()
        for layer in replay._LAYERS:
            (baseline / layer).mkdir()
        (baseline / 'snapshot-id').write_text('fixture')
        (baseline / 'formula.sqlite').write_bytes(b'fixture')
        policy = dict(snapshot='fixture', through=self.end, differences={}, st_source='a' * 64,
                      formula_sha256=sha256(b'fixture').hexdigest())
        raw = json.dumps(policy).encode()
        (root / 'comparison.json').write_bytes(raw)
        scope = dict(source='fixture', policy=sha256(raw).hexdigest(), commit=original, through=self.end,
                     st_source=policy['st_source'])
        start = root / 'operator-start.json'
        start.write_text(json.dumps(dict(scope, snapshot='fixture')))
        self.assertEqual(replay._generation_commit(root, head), original)
        part = scan / 'parts' / 'income-20171231.json'
        part.parent.mkdir()
        part.write_bytes(b'previous partition')

        def inspect_scan(root_, work, command, guard):
            self.assertNotEqual(root_, work)
            self.assertIn('--scan-only', command)
            self.assertIn(str(scan), command)
            checkout = Path(command[command.index(str(repo / '.git')) - 1]).parent
            self.assertEqual(git(checkout, 'rev-parse', 'HEAD').decode().strip(), original)
            raise MaintenanceYield('priority')

        with (patch('src.ops.patch_admission.business_lease', return_value=nullcontext()),
              patch.object(replay, 'preflight', return_value='test'),
              patch.object(replay, '_coordinate', side_effect=inspect_scan)):
            with self.assertRaises(MaintenanceYield):
                replay._launch(root, baseline, Mock())
        self.assertEqual(part.read_bytes(), b'previous partition')
        self.assertFalse((root / 'admission.sqlite').exists())
        report = json.dumps(dict(through=self.end, checked=4, partitions=4, errors=[], issues=[], identity='id')).encode()
        (scan / 'report.json').write_bytes(report)
        (scan / 'disclosures.json').write_bytes(b'[]')
        (scan / 'clearance.json').write_text(json.dumps(dict(
            scope=scope, report=sha256(report).hexdigest(), disclosures=sha256(b'[]').hexdigest())))
        request = replay._scan_request(original, root, baseline)
        (scan / 'reviewed-input').write_text(request + sha256(report).hexdigest())
        replay._prepare_generation(root, baseline)
        with replay._open_admission(root, dict(scope, pit_scan='id')):
            pass
        ledger = root / 'results-upper' / 'existing'
        ledger.write_bytes(b'accepted dates')
        before = {p: p.read_bytes() for p in scan.rglob('*') if p.is_file()}

        def inspect(root_, work, command, guard):
            self.assertEqual(root_, work)
            self.assertNotIn('--scan-only', command)
            checkout = Path(command[command.index(str(repo / '.git')) - 1]).parent
            self.assertEqual(git(checkout, 'rev-parse', 'HEAD').decode().strip(), original)
            self.assertEqual((checkout / 'src/version').read_text(), 'original')
            self.assertIn(str(checkout / 'src'), command)
            self.assertEqual(git(repo, 'rev-parse', 'HEAD').decode().strip(), head)
            self.assertEqual((repo / 'src/version').read_text(), 'new')
            raise MaintenanceYield('priority')

        with (patch('src.ops.patch_admission.business_lease', return_value=nullcontext()),
              patch.object(replay, 'preflight', return_value='test'),
              patch('src.ops.financial_pit_preflight.queue_report'),
              patch.object(replay, '_coordinate', side_effect=inspect) as run):
            with self.assertRaises(MaintenanceYield):
                replay._launch(root, baseline, Mock())
            self.assertEqual(run.call_count, 1)
            self.assertEqual(before, {p: p.read_bytes() for p in scan.rglob('*') if p.is_file()})
            start.write_text(json.dumps(dict(scope, commit=head, snapshot='fixture')))
            with self.assertRaisesRegex(replay.ReplayDifference, 'inconsistent'):
                replay._launch(root, baseline, Mock())
            start.unlink()
            self.assertEqual(replay._generation_commit(root, head), original)
            (scan / 'disclosures.json').write_bytes(b'corrupt')
            with self.assertRaisesRegex(replay.ReplayDifference, 'Preserving admitted replay'):
                replay._launch(root, baseline, Mock())
            self.assertEqual(run.call_count, 1)
            self.assertEqual(ledger.read_bytes(), b'accepted dates')

    def test_resume_reuses_approved_scan_without_opening_live_st(self):
        root, baseline = self.root / 'v4', self.root / 'baseline'
        root.mkdir()
        baseline.mkdir()
        policy = dict(snapshot='fixture', through=self.end, differences={}, st_source='a' * 64)
        (root / 'comparison.json').write_text(json.dumps(policy))
        (baseline / 'snapshot-id').write_text('fixture')
        scope = dict(source='fixture', through=self.end, st_source=policy['st_source'])
        calls = []

        def simulate(work, source, checkout, exe, *, scan_output=None):
            calls.append('scan' if scan_output else 'factors')
            if scan_output:
                report = dict(through=self.end, identity='id', issues=[], errors=[], checked=4, partitions=4)
                payload = json.dumps(report).encode()
                proof = dict(scope=scope, report=sha256(payload).hexdigest(), disclosures=sha256(b'[]').hexdigest())
                (scan_output / 'report.json').write_bytes(payload)
                (scan_output / 'disclosures.json').write_bytes(b'[]')
                (scan_output / 'clearance.json').write_text(json.dumps(proof))
            return ['test']

        def run(_root, work, _command, _guard):
            if work == root:
                raise MaintenanceYield('daily priority')
            return 0

        with (patch('src.ops.patch_admission.business_lease', return_value=nullcontext()),
              patch('src.ops.patch_ledger.git', side_effect=lambda _, cmd, *args: b'123' if cmd == 'rev-parse' else b''),
              patch.object(replay, 'preflight', return_value='test'), patch.object(replay, 'tarfile'),
              patch.object(replay.subprocess, 'run'), patch.object(replay, '_isolated_command', side_effect=simulate),
              patch.object(replay, '_coordinate', side_effect=run),
              patch.object(replay.STHistory, 'load', side_effect=AssertionError('live production read')),
              patch('src.ops.financial_pit_report.deliver_scan')):
            for _ in range(2):
                with self.assertRaises(MaintenanceYield):
                    replay._launch(root, baseline, Mock())
            self.assertEqual(calls, ['scan', 'factors', 'factors'])
            replay._launch(root, baseline, Mock(), scan_only=True, force=True)
            self.assertEqual(calls[-1], 'scan')
            (root / 'pit-scan' / 'disclosures.json').write_bytes(b'corrupt')
            scope['st_source'] = 'b' * 64
            with self.assertRaisesRegex(replay.ReplayDifference, 'Frozen ST'):
                replay._launch(root, baseline, Mock())
            self.assertEqual(calls, ['scan', 'factors', 'factors', 'scan', 'scan'])
            self.assertTrue((root / 'paused.json').is_file())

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

    def test_daily_logs_clean_and_conflicting_changes_without_replay_admission(self):
        self.sources['income'] = self._rows().iloc[:1]
        changes = {('income', self.period): {688565}}
        with (patch.object(financial_pit, '_read_daily', side_effect=lambda ids, t, p: self.sources.get(t, pd.DataFrame())),
              patch.object(gate, 'FinancialPIT', return_value=self.view),
              patch.object(gate, '_rules', return_value='rules'), patch.object(gate, '_identity', return_value='same'),
              patch.object(gate, 'Logger') as log, patch.object(gate, 'passed', side_effect=AssertionError)):
            self.assertEqual(gate.daily_scan(self.end, changes), (None, True))
            self.assertIn('checked 1/1 partitions', log.info.call_args.args[0])
            self.sources['income'] = self._rows()
            payload, complete = gate.daily_scan(self.end, changes)
            self.assertTrue(complete)
            self.assertIsNotNone(payload)
            self.assertIn('1 replay blockers', log.warning.call_args_list[0].args[0])
            self.assertIn('income/688565/20171231', log.warning.call_args_list[1].args[0])

    def test_indicator_receipt_and_daily_scope_follow_cash_only_from_2018q3(self):
        prior, start = 20180630, 20180930
        files = {}
        for table in ('indicator', 'cashflow'):
            files[table] = self.root / table
            files[table].write_bytes(b'first')

        def db_path(db, table):
            return SimpleNamespace(path_exact=lambda period: files.get(table, self.root / table))

        def identities():
            return [gate._identity(self.view, 'same', 'indicator', p, self.end) for p in (prior, start)]

        with (patch.object(gate.DB, 'DBPath', side_effect=db_path),
              patch.object(gate, 'FinancialPIT', return_value=self.view),
              patch.object(gate, '_rules', return_value='same'), patch.object(gate, 'Logger'),
              patch.object(gate, 'audit_period', return_value=([], {})) as audit):
            old = identities()
            files['cashflow'].write_bytes(b'changed')
            new = identities()
            self.assertEqual(old[0], new[0])
            self.assertNotEqual(old[1], new[1])
            changes = {('cashflow', prior): {100}, ('cashflow', start): {200}, ('indicator', start): {300}}
            self.assertEqual(gate.daily_scan(self.end, changes), (None, True))
            observed = [(call.args[1:3], call.kwargs['issuers']) for call in audit.call_args_list]
            self.assertEqual(observed, [(('cashflow', prior), {100}), (('cashflow', start), {200}),
                                        (('indicator', start), {200, 300})])

    def test_daily_continues_after_an_incomplete_scan_and_logs_no_changes(self):
        from src.api.pkgs import update

        with (patch.object(update, 'MACHINE', SimpleNamespace(updatable=True)),
              patch.object(update.CALENDAR, 'update_to', return_value=self.end),
              patch.object(update.DiskTTLCache, 'get', return_value=SimpleNamespace(valid_value=self.end)),
              patch.object(history, '_root', return_value=self.root), patch.object(history, 'Logger') as log,
              patch.object(Proj.email_attachments, 'append') as append,
              patch('src.data.CoreDataUpdater.update') as download,
              patch('src.data.SellsideDataUpdater.update') as sellside,
              patch('src.api.pkgs.custom.CustomDataUpdater.update'), patch('src.res.risk.api.RiskModelUpdater.update'),
              patch('src.ops.maintenance_jobs.market_ticker_alias.prepare_daily', return_value=True),
              patch('src.data.crawler.AnnouncementAgent.update'), patch('src.data.crawler.announcement.daily.log_summary'),
              patch('src.ops.tasks.update_records._UpdateRecords', []),
              patch.object(update.UpdateAPI, '_after_data_update') as downstream,
              patch.object(gate, '_rules', return_value='rules'), patch.object(gate, 'Logger') as audit_log,
              patch.object(gate, '_identity', side_effect=OSError('test unreadable'))):
            update.UpdateAPI.daily()
            self.assertIn('no changes due', log.info.call_args.args[0])
            sellside.side_effect = lambda: self.assertTrue(append.called)
            download.side_effect = lambda: history.record_pit_change('income', self.period, pd.DataFrame(), self._rows())
            update.UpdateAPI.daily()
            self.assertEqual(downstream.call_count, 2)
            self.assertIn('test unreadable', audit_log.warning.call_args.args[0])
            self.assertTrue(list((self.root / 'daily-pit/pending').glob('*.json')))
            append.assert_called_once()

    def test_general_only_loss_is_diagnostic(self):
        prior = self._rows().iloc[[0]].assign(**{REPLACED_FROM: 20210425})
        newer = self._rows().iloc[[0]].assign(f_ann_date=20210425, comp_type='2')
        self.sources['income'] = pd.concat([prior, newer], ignore_index=True)
        missing, = self._compare(self.view)
        self.assertEqual((missing['kind'], missing['modes'], missing['blocking']), ('missing', ['general'], False))

    def _cash(self, period=20180930):
        return pd.DataFrame([dict(secid=688565, end_date=period, ts_code='688565.SH', ann_date=self.day,
                                  f_ann_date=self.day, comp_type='1', report_type='1', update_flag=1,
                                  n_cashflow_act=100., c_pay_acq_const_fiolta=30., free_cashflow=fcf)
                             for fcf in (None, 45.)])

    def test_cross_template_cash_amounts_do_not_make_financial_firm_general(self):
        from src.data.loader import financial_data as fin

        period = 20180930
        cash = self._cash().assign(comp_type=['1', '2'], c_fr_sale_sg=[110., float('nan')],
                                   c_paid_goods_s=[20., float('nan')], pay_handling_chrg=[3., float('nan')])
        self.sources['cashflow'] = cash
        general, financial = cash.to_dict('records')
        amounts = ['c_fr_sale_sg', 'c_paid_goods_s', 'pay_handling_chrg']
        chosen = {field: source_row_digest(general) for field in amounts}
        chosen['comp_type'] = source_row_digest(financial)
        entry = general | dict(comp_type='2', table='cashflow', operation='combine', status='confirmed',
                               eligible_from=self.day+1, published_date=self.day, available_date=self.day+1,
                               vendor_date=self.day, selected=json.dumps(chosen), update_flag=99,
                               candidates='|'.join(sorted(set(chosen.values()))), fields='|'.join(chosen),
                               evidence='fixture', exclude_general=True)
        self.entries = pd.DataFrame([entry])
        view = self._view()
        key = 688565, period
        issues, _ = audit_period(view, 'cashflow', period, self.end)
        self.assertEqual([(i['from'], i['through']) for i in issues if i['blocking']], [(self.day, self.day)])
        selected, ties = view.statement('cashflow', period, self.day+1)
        self.assertTrue(ties.empty)
        self.assertEqual(selected.at[key, 'comp_type'], '2')
        for field in amounts:
            self.assertEqual(selected.at[key, field], general[field])
        self.assertTrue(pd.isna(selected.at[key, 'free_cashflow']))
        self.assertTrue(selected.at[key, '_withdrawn_free_cashflow'])
        with patch.object(fin, '_reviewed_pit', return_value=view):
            self.assertNotIn(key, fin._free_cash_flow_at(self.day+1, (period,)).index)
        self.sources['cashflow'] = cash.assign(n_cashflow_act=[101., 100.])
        self.assertEqual(len(view.statement('cashflow', period, self.day+1)[1]), 2)

    def test_cash_vendor_difference_keeps_computed_values_and_never_estimates_a_masked_field(self):
        from src.data.loader import financial_data as fin

        period = 20180930
        cash = self._cash()
        self.sources['cashflow'] = cash
        self.sources['income'] = self._rows().iloc[[0]].assign(
            end_date=period, fin_exp_int_exp=10., total_profit=100., income_tax=20.)
        issue, = audit_period(self.view, 'cashflow', period, self.end)[0]
        self.assertEqual((issue['kind'], issue['blocking'], issue['fields'], issue['modes']),
                         ('vendor_cash_masked', False, ['free_cashflow'], ['standard', 'general']))
        self.assertEqual(len(issue['rows']), 2)
        key = (688565, period)
        for frame in (cash, cash.iloc[::-1].reset_index(drop=True)):
            self.sources['cashflow'] = frame
            chosen, conflicts = self.view.statement('cashflow', period, self.day)
            self.assertTrue(conflicts.empty)
            self.assertEqual(len(chosen), 1)
            self.assertTrue(pd.isna(chosen.at[key, 'free_cashflow']))
            self.assertFalse(chosen.at[key, '_whole_blocked'])
            vendor = fin._whole_values(self.view, 'cashflow', period, self.day, ('free_cashflow',))
            self.assertIn(key, vendor.attrs['financial_pit_blocked'])
            with patch.object(fin, '_reviewed_pit', return_value=self.view):
                actual = fin._free_cash_flow_at(self.day, (period,))
                self.assertEqual((actual.at[key, 'fcf'], actual.at[key, 'fcff']), (70., 68.))
        newer = cash.iloc[[0]].assign(f_ann_date=self.day + 2, free_cashflow=87.)
        self.sources['cashflow'] = pd.concat([cash, newer], ignore_index=True)
        self.assertEqual(self.view.statement('cashflow', period, self.end)[0].at[key, 'free_cashflow'], 87.)

    def test_vendor_exception_rejects_early_special_and_mixed_filings(self):
        for period, frame in [(20180630, self._cash(20180630)),
                              (20180930, self._cash().assign(comp_type='2')),
                              (20180930, self._cash().assign(report_type='5')),
                              (20180930, self._cash().assign(n_cashflow_act=[100., 101.]))]:
            self.sources['cashflow'] = frame
            chosen, peers = self.view.statement('cashflow', period, self.day)
            self.assertEqual(len(peers), 2)
            self.assertTrue(chosen.iloc[0]['_whole_blocked'])
            self.assertTrue(audit_period(self.view, 'cashflow', period, self.end)[0][0]['blocking'])

    def test_reviewed_indicator_keeps_only_verified_template_and_uses_latest_cash(self):
        from src.data.loader import financial_data as fin

        period, code, change = 20180930, 688565, self.day + 2
        key = code, period
        indicators = pd.DataFrame([dict(secid=code, end_date=period, ts_code=symbol, update_flag=1,
                                        ann_date=self.day, fcff=value, fcfe=11., bps=2.)
                                   for symbol, value in [('688565.SH', 6.), ('888888.BJ', 8.)]])
        original = self._cash().iloc[[0]]
        revised = original.assign(f_ann_date=change, n_cashflow_act=125.)
        cash = pd.concat([original, revised], ignore_index=True)
        self.sources.update(indicator=indicators, cashflow=cash, income=self._rows().iloc[[0]].assign(
            end_date=period, fin_exp_int_exp=10., total_profit=100., income_tax=20.))

        def proofs(frame: pd.DataFrame) -> frozenset[str]:
            return frozenset(source_row_digest(row) for row in frame.to_dict('records'))

        template = financial_pit._CashTemplate(change, code, change, proofs(indicators), proofs(original),
                                                proofs(revised), proofs(cash))
        self.assertEqual(len(self.view.statement('indicator', period, change)[1]), 2)
        with patch.object(financial_pit, '_reviewed_cash_templates', return_value={(code, period, self.day): [template]}):
            issues, _ = audit_period(self.view, 'indicator', period, self.end)
            self.assertTrue(issues)
            self.assertTrue(all(i['kind'] == 'vendor_cash_masked' for i in issues))
            with patch.object(fin, '_reviewed_pit', return_value=self.view):
                for day, expected in ((self.day, 70.), (change, 95.)):
                    chosen, peers = self.view.statement('indicator', period, day)
                    self.assertTrue(peers.empty)
                    self.assertFalse(chosen.at[key, '_whole_blocked'])
                    self.assertTrue(pd.isna(chosen.at[key, 'fcff']))
                    self.assertEqual(chosen.at[key, 'bps'], 2.)
                    actual = fin._free_cash_flow_at(day, (period,))
                    self.assertEqual(actual.at[key, 'fcf'], expected)
                    if day == change:
                        self.assertTrue(pd.isna(actual.at[key, 'fcff']))
                    else:
                        self.assertEqual(actual.at[key, 'fcff'], 68.)
                income = self.sources['income']
                self.sources['income'] = pd.concat([income, income.assign(f_ann_date=change)], ignore_index=True)
                self.assertEqual(fin._free_cash_flow_at(change, (period,)).at[key, 'fcff'], 93.)
            for altered in (revised, original, cash.assign(comp_type='2'), cash.assign(n_cashflow_act=128.),
                            cash.assign(ts_code='000001.SZ'), cash.assign(**{AVAILABLE_FROM: self.day+1})):
                self.sources['cashflow'] = altered
                self.assertEqual(len(self.view.statement('indicator', period, change)[1]), 2)
            self.sources['cashflow'] = cash
            self.sources['indicator'] = indicators.assign(fcff=[4., 8.])
            self.assertEqual(len(self.view.statement('indicator', period, change)[1]), 2)
            corrected = indicators.iloc[[0]].assign(ann_date=change+1, fcff=93.)
            self.sources['indicator'] = pd.concat([indicators, corrected], ignore_index=True)
            self.assertEqual(self.view.statement('indicator', period, self.end)[0].at[key, 'fcff'], 93.)

    def test_public_filing_can_prove_template_but_never_supply_cash(self):
        from src.data.loader import financial_data as fin

        period, code = 20180930, 688565
        key = code, period
        indicators = pd.DataFrame([dict(secid=code, end_date=period, ts_code=symbol, update_flag=1,
                                        ann_date=self.day, fcff=value, bps=2.)
                                   for symbol, value in [('688565.SH', 6.), ('888888.BJ', 8.)]])
        self.sources.update(indicator=indicators, cashflow=pd.DataFrame())
        pair = frozenset(source_row_digest(row) for row in indicators.to_dict('records'))
        proof = financial_pit._CashTemplate(self.day, code, self.day, pair, frozenset(), frozenset(),
                                             frozenset(), public=True)
        reviewed = {(code, period, self.day): [proof]}
        with patch.object(financial_pit, '_reviewed_cash_templates', return_value=reviewed):
            issues, _ = audit_period(self.view, 'indicator', period, self.end)
            self.assertEqual([i['kind'] for i in issues], ['vendor_cash_masked'])
            chosen, peers = self.view.statement('indicator', period, self.day)
            self.assertTrue(peers.empty)
            self.assertTrue(pd.isna(chosen.at[key, 'fcff']))
            self.assertTrue(chosen.at[key, '_withdrawn_fcff'])
            self.assertEqual(chosen.at[key, 'bps'], 2.)
            with patch.object(fin, '_reviewed_pit', return_value=self.view):
                self.assertNotIn(key, fin._free_cash_flow_at(self.day, (period,)).index)
            self.sources['indicator'] = indicators.assign(fcff=[5., 8.])
            self.assertEqual(len(self.view.statement('indicator', period, self.day)[1]), 2)
            self.sources['indicator'] = indicators
            self.sources['cashflow'] = self._cash().iloc[[0]]
            self.assertEqual(len(self.view.statement('indicator', period, self.day)[1]), 2)
            later = indicators.iloc[[0]].assign(ann_date=self.day+1, fcff=93.)
            self.sources['indicator'] = pd.concat([indicators, later], ignore_index=True)
            self.assertEqual(self.view.statement('indicator', period, self.end)[0].at[key, 'fcff'], 93.)

    def test_indicator_needs_contemporaneous_template_and_rechecks_cash_changes(self):
        period = 20180930
        indicators = pd.DataFrame([dict(secid=688565, end_date=period, ts_code=code, update_flag=1,
                                        ann_date=self.day, fcff=value, fcfe=11., bps=2.)
                                   for code, value in [('688565.SH', 6.), ('888888.BJ', 8.)]])
        self.sources['indicator'] = indicators
        regular = self._cash().iloc[[0]].assign(**{AVAILABLE_FROM: self.day+1, REPLACED_FROM: self.day+3})
        bank = regular.assign(comp_type='2', **{AVAILABLE_FROM: self.day+3, REPLACED_FROM: pd.NA})
        self.sources['cashflow'] = pd.concat([regular, bank], ignore_index=True)
        self.assertIn(self.day + 3, self.view.dates('indicator', period))
        found, _ = audit_period(self.view, 'indicator', period, self.end)
        self.assertEqual([(i['from'], i['through'], i['kind']) for i in found],
                         [(self.day, self.day, 'conflict'), (self.day+1, self.day+2, 'vendor_cash_masked'),
                          (self.day+3, self.end, 'conflict')])
        for day in range(self.day, self.end + 1):
            chosen, peers = self.view.statement('indicator', period, day)
            self.assertEqual(peers.empty, day in (self.day+1, self.day+2))
            if peers.empty:
                self.assertTrue(pd.isna(chosen.iloc[0].fcff))
                self.assertEqual((chosen.iloc[0].bps, chosen.iloc[0].fcfe), (2., 11.))
        self.sources['cashflow'] = self._cash().assign(f_ann_date=self.day-1)
        self.assertEqual(len(self.view.statement('indicator', period, self.end)[1]), 2)
        self.sources['cashflow'] = regular
        self.sources['indicator'] = indicators.assign(bps=[2., 3.])
        self.assertEqual(len(self.view.statement('indicator', period, self.day+1)[1]), 2)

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

        with (patch('src.ops.patch_admission.business_lease', return_value=nullcontext()),
              patch('src.ops.patch_ledger.git', side_effect=lambda _, cmd, *args: b'123' if cmd == 'rev-parse' else b''),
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
