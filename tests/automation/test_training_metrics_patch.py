"""Check compact exports from the current training metrics writer."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.ops.artifact_exchange.core import Config
from src.proj import PATH, Save
from src.res.model.evaluation.metric.stage_metrics import ModelMetrics
from src.res.model.evaluation.metric.workbooks import EPOCH_KEYS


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
        self.enterContext(patch.object(PATH, 'lc_machine', self.root / 'machine'))
        self.enterContext(patch.object(PATH, 'model', self.root / 'models'))
        self.live = self.root / 'models/nn/gru@test'
        self.history = self.root / 'models/archive/nn@gru@test.20220101000000'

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
