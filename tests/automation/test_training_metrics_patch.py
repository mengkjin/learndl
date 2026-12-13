"""Exercise compact metrics, historical migration, and per-build receiver routing."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from src.api.learndl_monitor.artifact_library import Library
from src.automation.artifact_exchange.core import Config, digest, receive
from src.automation.artifact_exchange.model_builds import INDEX, archived_builds
from src.automation.artifact_exchange.research import model_result_specs
from src.automation.version_patch import load_patch_support
from src.proj import PATH, Save
from src.res.model.analytic.factor_sequence.compare_v5 import _fit_detail
from src.res.model.analytic.factor_sequence.context_diagnostics import epoch_curves
from src.res.model.runtime.metric.stage_metrics import ModelMetrics
from src.res.model.runtime.metric.workbooks import EPOCH_KEYS
from src.shared.file_ops import atomic_json
from src.res.model.runtime.model_properties import write_properties

migration = load_patch_support('0.7.28', 'training_metrics')

WORKBOOK = 'model.0.20220104.xlsx'
MODEL = 'nn@gru@test'
FIRST = {'kind': 'build', 'name': 'build20220101.000000.0', 'fingerprint': 'a' * 32}
SECOND = {'kind': 'build', 'name': 'build20220101.000000.1', 'fingerprint': 'b' * 32}


def tables(rankic):
    epochs = pd.DataFrame([(0, 0, 0, 0), (0, 0, 0, 1), (0, 1, 1, 1)], columns=EPOCH_KEYS)
    steps = [3, 2, 4]
    result = {'submodel_attempts': pd.DataFrame([{'attempt': 'Trial0-1', 'selected': True}])}
    for dataset in ('train', 'valid'):
        result[f'{dataset}_epoch_totals'] = epochs.assign(rankic=rankic)
        n = steps if dataset == 'train' else [1, 1, 2]
        result[f'{dataset}_batch_totals'] = epochs.loc[epochs.index.repeat(n)].reset_index(drop=True)
    return result


class TrainingMetricsPatchTest(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp).resolve()
        shared = self.root / 'share'
        (shared / '.stfolder').mkdir(parents=True)
        self.pub = Config(True, 'publisher', shared, self.root / 'pub', self.root / 'project-results', source_host='server')
        self.rec = Config(True, 'receiver', shared, self.root / 'rec', self.root / 'receiver-results', source_host='client')
        self.ctx = SimpleNamespace(backup_dir=self.root / 'backup')
        self.enterContext(patch.object(PATH, 'lc_machine', self.root / 'machine'))
        self.enterContext(patch.object(PATH, 'model', self.root / 'models'))
        self.live = self.root / 'models/nn/gru@test'
        self.history = self.root / 'models/archive/nn@gru@test.20220101000000'
        self.enterContext(patch.object(migration, 'source_models', return_value=[
            (SimpleNamespace(full_name=MODEL), self.live, ''), (SimpleNamespace(full_name=MODEL), self.history, '20220101000000'),
        ]))

    def test_native_export_produces_compact_subset(self):
        metric = ModelMetrics.__new__(ModelMetrics)
        metric.collected = True
        metric.key = {'model_num': 0, 'model_date': 20220104}
        metric.tables = {name: [] for name in tables(.01) if name != 'submodel_attempts'}
        metric.collected_tables = {name: frame.assign(stage='fit', model_date=20220104, model_num=0, submodel='best')
                                   for name, frame in tables(.01).items() if name in metric.tables}
        metric.submodel_attempts = {('Trial0-1', 'best'): {'attempt': 'Trial0-1'}}
        metric.selected_submodel_attempts = {'best': 'Trial0-1'}
        metric.export(self.live / 'snapshot/metrics_full', self.live / 'results/metrics')
        Save.async_wait_all(raise_first_error=True)
        with pd.ExcelFile(self.live / 'results/metrics' / WORKBOOK) as book:
            self.assertEqual(set(book.sheet_names), {'train_epoch_totals', 'valid_epoch_totals', 'submodel_attempts'})
            self.assertEqual(pd.read_excel(book, 'train_epoch_totals').batch_steps.tolist(), [3, 2, 4])
            self.assertEqual(pd.read_excel(book, 'valid_epoch_totals').batch_steps.tolist(), [1, 1, 2])
        with pd.ExcelFile(self.live / 'snapshot/metrics_full' / WORKBOOK) as book:
            self.assertIn('train_batch_totals', book.sheet_names)
            self.assertNotIn('batch_steps', pd.read_excel(book, 'train_epoch_totals'))

    def test_patch_delivery_retry_and_external_catalog(self):
        originals = {}
        for base, identity, rankic in ((self.live, FIRST, .01), (self.history, SECOND, .02)):
            write_properties(base / 'metadata/property.jsonl', {'build': identity})
            original = base / 'snapshot/metrics' / WORKBOOK
            Save.dfs(tables(rankic), original)
            originals[original] = original.read_bytes()
        # Historical FactorSeq comparison must calculate the same result after migration.
        atomic_json(self.live / 'results/factor_context_v4/fit/20220104.0.json',
                    {'best_attempt': 'Trial0-1', 'best_epoch': 1, 'phase': 1})
        (self.live / 'logs').mkdir()
        (self.live / 'logs/train.md').write_text('@20220104|Trial0-1 ModelEpoch#1 stop|\n')
        stats, legacy_curve = _fit_detail(self.live, 20220104)

        with patch.object(Config, 'load', return_value=self.pub):
            migration.apply(self.ctx)
            self.assertTrue(migration.verify(self.ctx))
        packets = list(self.pub.inbox.rglob('*.zip'))
        self.assertEqual(len(packets), 2)
        with patch.object(Config, 'load', return_value=self.pub):
            migration.apply(self.ctx)
        self.assertEqual(set(self.pub.inbox.rglob('*.zip')), set(packets))
        self.assertEqual([row['status'] for row in receive(self.rec)], ['received', 'received'])
        specs = model_result_specs(self.live, MODEL)
        self.assertTrue(any(f'metrics/{WORKBOOK}' in spec.members for spec in specs if spec.members))
        for path, content in originals.items():
            self.assertFalse(path.exists())
            self.assertEqual((path.parent.with_name('metrics_full') / path.name).read_bytes(), content)
        actual, current = _fit_detail(self.live, 20220104)
        self.assertEqual(actual, stats)
        pd.testing.assert_frame_equal(legacy_curve, current)
        self.assertEqual(actual['steps_to_peak'], 9)

        library = Library('model_preview', self.rec, self.root / 'monitor')
        received = [row for row in library.rows().values() if row.get('relative') == f'results/metrics/{WORKBOOK}']
        by_build = {row['build']: row for row in received if row['host'] == 'server'}
        self.assertEqual(set(by_build), {FIRST['name'], SECOND['name']})
        for build, index in archived_builds(self.rec):
            self.assertFalse((build / 'snapshot').exists())
            self.assertEqual(by_build[build.name]['path'], build / 'results/metrics' / WORKBOOK)
            self.assertIn(f'results/metrics/{WORKBOOK}', index['files'])
            pd.testing.assert_series_equal(pd.read_excel(build / 'results/metrics' / WORKBOOK,
                                                         sheet_name='train_epoch_totals').rankic,
                                           pd.Series([.01 if build.name == FIRST['name'] else .02] * 3, name='rankic'))
            report = build / 'curve-test'
            report.mkdir()
            epoch_curves(build, report)
            self.assertEqual(len(pd.read_csv(report / 'epoch_curves.csv')), 6)

    def test_stale_and_corrupt_summaries_are_rebuilt_and_backfill_preserves_run_state(self):
        source = self.live / 'snapshot/metrics_full' / WORKBOOK
        target = self.live / 'results/metrics' / WORKBOOK
        Save.dfs(tables(.11), source)
        target.parent.mkdir(parents=True)
        target.write_bytes(b'incomplete')
        write_properties(self.live / 'metadata/property.jsonl', {'build': FIRST})
        build = self.rec.results / 'external/models/server' / MODEL / FIRST['name']
        history = {'status': 'failed', 'created_at': '20200101T000000000000Z',
                   'runs': {'train': {'status': 'failed', 'package': 'old', 'stamp': '20200101T000000000000Z'}}}
        atomic_json(build / INDEX, history | {'build': FIRST, 'host': 'server', 'model': MODEL, 'files': {}})
        with patch.object(Config, 'load', return_value=self.pub):
            migration.apply(self.ctx)
            self.assertTrue(migration.verify(self.ctx))
            Save.dfs(tables(.77), source)
            self.assertFalse(migration.verify(self.ctx))
            migration.apply(self.ctx)
            target.write_bytes(b'broken again')
            self.assertFalse(migration.verify(self.ctx))
            migration.apply(self.ctx)
            with patch.object(migration, '_convert', side_effect=AssertionError('unexpected rebuild')):
                self.ctx.backup_dir = self.root / 'new-attempt/backup'
                migration.apply(self.ctx)
                self.assertTrue(migration.verify(self.ctx))
        self.assertTrue(all(row['status'] == 'received' for row in receive(self.rec)))
        index = json.loads((build / INDEX).read_bytes())
        self.assertEqual({key: index[key] for key in history}, history)
        file = index['files'][f'results/metrics/{WORKBOOK}']
        self.assertEqual(file['run'], '')
        self.assertEqual(file['sha256'], digest(target))
        self.assertEqual(pd.read_excel(build / file['path'], 'train_epoch_totals').rankic.tolist(), [.77] * 3)

    def test_broken_standalone_summary_cannot_be_published(self):
        target = self.live / 'results/metrics' / WORKBOOK
        target.parent.mkdir(parents=True)
        target.write_bytes(b'incomplete')
        with patch.object(Config, 'load', return_value=self.pub), self.assertRaises(ValueError):
            migration.apply(self.ctx)
        self.assertFalse(list(self.pub.inbox.rglob('*.zip')))

    def test_existing_external_legacy_workbook_can_be_indexed_locally(self):
        build = self.rec.results / 'external/models/archive/server' / MODEL / FIRST['name']
        source = build / 'snapshot/metrics' / WORKBOOK
        Save.dfs(tables(.03), source)
        legacy = source.relative_to(build).as_posix()
        full = f'snapshot/metrics_full/{WORKBOOK}'
        source_record = {'path': legacy, 'sha256': digest(source), 'run': 'original'}
        atomic_json(build / INDEX, {'build': FIRST, 'files': {legacy: source_record}})
        with patch.object(Config, 'load', return_value=self.rec):
            # Simulate stopping after the directory move and before the receiver index is saved.
            with patch.object(migration, 'atomic_json', side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    migration.apply(self.ctx)
            self.assertFalse(source.exists())
            migration.apply(self.ctx)
            self.assertTrue(migration.verify(self.ctx))
            first = (build / INDEX).read_bytes()
            migration.apply(self.ctx)
            self.assertEqual((build / INDEX).read_bytes(), first)
        self.assertTrue((build / 'results/metrics' / WORKBOOK).is_file())
        self.assertEqual(digest(build / full), source_record['sha256'])
        files = json.loads(first)['files']
        self.assertNotIn(legacy, files)
        self.assertEqual(files[full], source_record | {'path': full})
        self.assertEqual(files[f'results/metrics/{WORKBOOK}']['run'], 'original')

    def test_merge_already_renamed_directory_without_overwriting_conflicting_workbook(self):
        legacy = self.live / 'snapshot/metrics'
        full = self.live / 'snapshot/metrics_full'
        legacy.mkdir(parents=True)
        full.mkdir()
        (legacy / WORKBOOK).write_bytes(b'old')
        (full / WORKBOOK).write_bytes(b'new')
        another = legacy / 'model.0.20230104.xlsx'
        another.write_bytes(b'another')
        with self.assertRaisesRegex(ValueError, 'Conflicting full metrics'):
            migration._move_full(self.live)
        self.assertTrue(another.exists())
        self.assertEqual((legacy / WORKBOOK).read_bytes(), b'old')
        (full / WORKBOOK).write_bytes(b'old')
        migration._move_full(self.live)
        self.assertFalse(legacy.exists())
        self.assertEqual((full / WORKBOOK).read_bytes(), b'old')
        self.assertEqual((full / another.name).read_bytes(), b'another')
