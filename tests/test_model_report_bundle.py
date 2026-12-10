"""Verify model report sheets, native preview and restart-safe workbook migration."""

from __future__ import annotations

from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
from openpyxl import Workbook

from src.api.learndl_monitor.artifact_library import Library
from src.automation.artifact_exchange.core import Config
from src.automation.version_patch import Context
from src.shared.model_report import (
    BASIC_REPORT, DETAIL_REPORT, ReportReader, convert_workbook, replace_sheets, write_report,
)


class ModelReportBundleTest(TestCase):
    def test_native_sheet_index_headers_and_selective_replacement(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / BASIC_REPORT
            columns = pd.MultiIndex.from_tuples([('best', 'rankic'), ('last', 'rankic')], names=['submodel', 'metric'])
            main = pd.DataFrame([[.4, .5]] * 50, columns=columns, index=pd.Index(range(50), name='date'))
            rows = pd.DataFrame({'date': [20260105, 20260106], 'ic': [.5, .6]})
            write_report(path, {'summary': main, 'scores': rows})
            catalog = Library.__new__(Library)
            catalog.kind = 'model_preview'
            preview = catalog.spreadsheet({'type': 'file', 'path': path}, 0)
            self.assertEqual(preview['sheets'], ['summary', 'scores'])
            self.assertEqual(preview['rows'][:3], [['', 'best', 'last'], ['date', 'rankic', 'rankic'], ['0', '0.4', '0.5']])
            self.assertEqual(len(preview['rows']), 40)

            with ReportReader(path) as report:
                original = report.member_bytes('summary')
            replace_sheets(path, {'scores': rows.assign(ic=[.1, .2])})
            with ReportReader(path) as report:
                self.assertEqual(report.member_bytes('summary'), original)
                self.assertEqual(report.table('scores').ic.tolist(), [.1, .2])

    def test_preview_projects_columns_and_slices_multiple_batches_before_decoding(self):
        from io import BytesIO
        from pyarrow.feather import read_table, write_feather

        from src.shared import model_report

        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / DETAIL_REPORT
            frame = pd.DataFrame({f'v{i}': list(range(100)) for i in range(24)},
                                 index=pd.RangeIndex(1000, 1200, 2, name='session'))
            encoded = read_table(BytesIO(model_report._encode(frame, False)))
            data = BytesIO()
            write_feather(encoded, data, chunksize=16)
            model_report._write_members(path, [('scores', data.getvalue())])
            with ReportReader(path) as report, patch.object(
                model_report, '_decode_table', wraps=model_report._decode_table,
            ) as decode:
                preview = report.preview()
                visible = decode.call_args.args[0]
                self.assertEqual(visible.shape, (39, 19))
                self.assertEqual(preview['rows'][0], ['session', *frame.columns[:19]])
                self.assertEqual(preview['rows'][1], ['1000', *(['0'] * 19)])
                self.assertEqual(preview['rows'][-1], ['1076', *(['38'] * 19)])

    def test_native_numeric_group_labels_keep_the_pandas_object_axis(self):
        from src.shared.model_report import _decode

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / DETAIL_REPORT
            groups = pd.Index([1, 2.0], dtype=object, name='group')
            frame = pd.DataFrame([[.3, .6]], columns=groups)
            write_report(path, {'factor@group_return': frame})
            with ReportReader(path) as report:
                with report._extract('factor@group_return') as file:
                    decoded, _ = _decode(file)
                pd.testing.assert_frame_equal(decoded, frame, check_exact=True)
                self.assertEqual(report.preview()['rows'][0], ['1', '2.0'])

    def test_historical_preview_preserves_multirow_headers_and_mixed_cells(self):
        with TemporaryDirectory() as tmp:
            source, target = (Path(tmp) / name for name in ('old.xlsx', DETAIL_REPORT))
            workbook = Workbook()
            sheet = workbook.active
            assert sheet is not None
            sheet.title = 'factor@ic_curve'
            sheet.append(['factor_name', 'benchmark', 'date', 'ic'])
            sheet.append(['best', 'univ', 20260105, .3])
            sheet.append([None, None, 20260106, .5])
            legacy = workbook.create_sheet('multiheader')
            legacy.append([None, 'best', 'last'])
            legacy.append(['date', 'ic', 'ic'])
            legacy.append([20260105, 0.1, 'missing'])
            workbook.save(source)
            convert_workbook(source, target)
            with ReportReader(target) as report:
                self.assertEqual(report.sheet_names, ['factor@ic_curve', 'multiheader'])
                self.assertEqual(report.table('factor@ic_curve').date.tolist(), [20260105, 20260106])
                self.assertEqual(report.preview('multiheader')['rows'][-1], ['20260105', '0.1', 'missing'])

    def test_migrated_table_preserves_excel_inference_and_duplicate_headers(self):
        with TemporaryDirectory() as tmp:
            source, target = (Path(tmp) / name for name in ('old.xlsx', DETAIL_REPORT))
            book = Workbook()
            sheet = book.active
            assert sheet is not None
            sheet.append(['entry', 'score', 'score', None])
            sheet.append(['20260105', '0.8', None, 'best'])
            sheet.append(['20260106', '0.9', 'NA', None])
            book.save(source)
            convert_workbook(source, target)
            with ReportReader(source) as old, ReportReader(target) as new:
                pd.testing.assert_frame_equal(old.table(sheet.title), new.table(sheet.title))
                self.assertEqual(new.preview()['rows'][1][0], '20260105')

    def test_grid_keeps_excel_integer_cells_alongside_decimals_and_blanks(self):
        with TemporaryDirectory() as tmp:
            source, target = (Path(tmp) / name for name in ('old.xlsx', BASIC_REPORT))
            book = Workbook()
            sheet = book.active
            assert sheet is not None
            sheet.append([1, None])
            sheet.append([1.5, 2])
            book.save(source)
            convert_workbook(source, target)
            with ReportReader(target) as report:
                self.assertEqual(report.preview()['rows'], [['1', ''], ['1.5', '2']])

    def test_patch_preserves_workbook_if_existing_archive_contains_unreadable_feather(self):
        from runpy import run_path
        from src.shared import model_report

        script = Path(__file__).resolve().parents[1] / 'scripts/.version_patch/0.7.28/003_convert_model_reports.py'
        install = run_path(str(script))['_install']
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'basic_test.xlsx'
            pd.DataFrame({'score': [.5]}).to_excel(source)
            target = source.with_suffix('.tar')
            model_report._write_members(target, [('scores', b'invalid Feather')])
            job = dict(base=str(root), relative=source.name, canonical=sha256(target.read_bytes()).hexdigest(),
                       sha256=sha256(source.read_bytes()).hexdigest(), external=False)
            with self.assertRaises(ValueError):
                install(job, root)
            self.assertTrue(source.is_file())

    def test_followup_reconciles_verified_retest_and_protects_later_changes(self):
        from runpy import run_path
        from src.automation.artifact_exchange.core import digest
        from src.proj import MACHINE, PATH

        script = PATH.main / 'scripts/.version_patch/0.7.28/004_reconcile_retested_reports.py'
        migration = run_path(str(script))
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            models = root / 'models'
            base = models / 'nn/gru@test'
            relative = Path('results/basic_test.xlsx')
            target = (base / relative).with_suffix('.tar')
            write_report(target, {'scores': pd.DataFrame({'score': [.1]})})
            old = digest(target)
            backup = root / 'attempts/first/backup'
            backup.mkdir(parents=True)
            ctx = Context(root, '0.7.28', '0.7.28', backup.parent / 'patch.log', backup)
            reports = root / 'model_report_feather'
            workbook = reports / '0' / relative.name
            workbook.parent.mkdir(parents=True)
            pd.DataFrame({'score': [.9]}).to_excel(workbook, sheet_name='scores', index=False)
            job = dict(base=str(base), relative=str(relative), sha256=digest(workbook), canonical=old, external=False)
            (reports / 'plan.json').write_text(json.dumps([job]))
            work = models / '.version-patch-0.7.28-002' / base.relative_to(models)
            work.mkdir(parents=True)
            plan = work / 'plan.json'
            with patch.object(PATH, 'model', models), patch.object(MACHINE, 'platform_server', True):
                plan.write_text(json.dumps({str(relative): 'unrelated-workbook'}))
                migration['apply'](ctx)
                self.assertEqual(digest(target), old)
                plan.write_text(json.dumps({str(relative): job['sha256']}))
                migration['apply'](ctx)
                self.assertTrue(migration['verify'](ctx))
                self.assertEqual(digest(work / 'reports/basic_test/original.tar'), old)
                with ReportReader(target) as report:
                    self.assertEqual(report.table('scores').score.tolist(), [.9])
                first = target.stat().st_mtime_ns
                migration['apply'](ctx)
                self.assertEqual(target.stat().st_mtime_ns, first)
                write_report(target, {'scores': pd.DataFrame({'score': [.95]})})
                self.assertFalse(migration['verify'](ctx))
                with self.assertRaisesRegex(ValueError, 'changed after patch 003'):
                    migration['apply'](ctx)
                with ReportReader(target) as report:
                    self.assertEqual(report.table('scores').score.tolist(), [.95])

    def test_patch_converts_in_parallel_and_retries_with_new_attempt_directory(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/.version_patch/0.7.28/003_convert_model_reports.py'
        spec = importlib.util.spec_from_file_location('report_patch', script)
        assert spec is not None and spec.loader is not None
        from importlib.util import module_from_spec
        patch_module = module_from_spec(spec)
        spec.loader.exec_module(patch_module)
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            live = root / 'models/nn/gru@one'
            external = root / 'results/external/models/server/nn@gru@one/build20260101.000000.0'
            records = {}
            for base, name in ((live, BASIC_REPORT), (external, DETAIL_REPORT)):
                workbook = base / 'results' / Path(name).with_suffix('.xlsx')
                workbook.parent.mkdir(parents=True)
                pd.DataFrame({'ic': [.6]}).to_excel(workbook, sheet_name='results', index=False)
                records[base] = workbook
            relative = records[external].relative_to(external).as_posix()
            record = dict(path=relative, sha256=sha256(records[external].read_bytes()).hexdigest(),
                          stamp='20261209T010000Z', sequence=31, package='run-original', run='run', kind='reports',
                          size=records[external].stat().st_size)
            index = external / 'build.json'
            index.write_text(json.dumps({'build': {'name': external.name, 'fingerprint': 'invariant'},
                                         'files': {relative: record}}))
            receipt = live / 'snapshot/test_resume.json'
            receipt.parent.mkdir()
            original = records[live].stat()
            receipt.write_text(json.dumps({'version': 2, 'basic_outputs': {
                'basic_test.xlsx': [original.st_size, original.st_mtime_ns],
            }}))
            cfg = Config(enabled=False, role='receiver', shared_root=root / 'share', state=root / 'state',
                         results=root / 'results', source_host='local')

            def context(attempt):
                folder = root / 'version_patch' / 'attempts' / attempt
                backup = folder / 'backup'
                backup.mkdir(parents=True)
                return Context(root, '0.7.28', '0.7.28', folder / 'patch.log', backup)

            first, retry = context('first'), context('retry')
            with patch.object(patch_module.Config, 'load', return_value=cfg), patch.object(
                patch_module, 'source_models', return_value=[(None, live, '')],
            ):
                install = patch_module._install
                installed = 0
                def interrupt(job, directory):
                    nonlocal installed
                    install(job, directory)
                    installed += 1
                    if installed == 1:
                        raise RuntimeError('simulated interruption after one installed report')
                with patch.object(patch_module, '_install', side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                        patch_module.apply(first)
                self.assertFalse(patch_module.verify(first))
                patch_module.apply(retry)
                self.assertTrue(patch_module.verify(retry))
            self.assertTrue(all(not path.exists() for path in records.values()))
            swapped = json.loads(index.read_text())
            self.assertEqual(swapped['build']['fingerprint'], 'invariant')
            self.assertEqual(list(swapped['files']), [f'results/{DETAIL_REPORT}'])
            self.assertEqual(swapped['files'][f'results/{DETAIL_REPORT}']['sequence'], 31)
            self.assertIn(BASIC_REPORT, json.loads(receipt.read_text())['basic_outputs'])
