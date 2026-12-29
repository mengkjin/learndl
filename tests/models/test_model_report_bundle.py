"""Verify model report sheets, native preview and restart-safe workbook migration."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd
from openpyxl import Workbook

from src.api.learndl_monitor.artifact_library import Library
from src.shared.model_report import (
    BASIC_REPORT, DETAIL_REPORT, ReportReader, convert_workbook, replace_sheets, write_report,
)


class ModelReportBundleTest(TestCase):
    def test_individual_display_snapshot_keeps_the_row_and_column_labels(self):
        from src.api.cli.preview.reader import AutomaticReader
        from src.shared.model_report import write_report_snapshot

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'snapshot' / 'basic_test' / 'test_by_model.feather'
            frame = pd.DataFrame([[.5]], index=pd.Index([3], name='model'),
                                 columns=pd.MultiIndex.from_tuples([('best', 'ic')], names=['submodel', 'metric']))
            write_report_snapshot(path, frame)
            result = AutomaticReader().read(path).payload
            assert isinstance(result, pd.DataFrame)
            pd.testing.assert_frame_equal(result, frame)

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
