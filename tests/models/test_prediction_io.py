"""Keep reading, repairing and delivering predictions explicitly separated."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src.ops.artifact_exchange import production
from src.proj import DB, PATH
from src.res.model.core.model_path import PredictorPath

__all__ = ['PredictionIOTest']


class PredictionIOTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'pred', self.root))
        self.model = PredictorPath('nn@gru@sample@2', 0, pred_name='strategy')
        self.record_save = production.saved
        self.notify = self.enterContext(patch.object(production, 'saved'))
        self.old = DB.path('pred', 'strategy', 20240104)
        self.new = DB.path('pred', 'strategy', 20240105)
        self.assertTrue(self.old.is_relative_to(self.root) and self.new.is_relative_to(self.root))

    def seed(self, column: str):
        frame = pd.DataFrame({'secid': [600001, 600002], column: [0.2, float('nan')]})
        DB.save(frame, 'pred', 'strategy', 20240104)
        return frame.rename(columns={column: 'strategy'})

    def test_exact_and_closest_reads_are_pure(self):
        for column in ('sample', 'sample@2', 'strategy'):
            with self.subTest(column=column):
                expected = self.seed(column)
                original = self.old.read_bytes()
                with patch.object(DB, 'save', side_effect=AssertionError('read attempted a write')):
                    self.assertTrue(self.model.load_pred(20240105).empty)
                    for day in (20240105, 20240104):
                        result = self.model.load_pred(day, closest=day == 20240105)
                        pd.testing.assert_frame_equal(result, expected, check_dtype=False)
                self.assertEqual(self.old.read_bytes(), original)
                self.assertFalse(self.new.exists())
                self.notify.assert_not_called()

    def test_save_keeps_original_publish_policy(self):
        frame = self.seed('sample')
        self.model.save_pred(frame, 20240105)
        self.notify.assert_called_once_with(self.new, True)
        self.model.save_pred(frame, 20240105, overwrite=False)
        self.notify.assert_called_once_with(self.new, True)
        pd.testing.assert_frame_equal(self.model.load_pred(20240105), frame, check_dtype=False)

    def test_unknown_or_ambiguous_legacy_columns_fail_closed(self):
        for values in ({'other': [1.]}, {'sample': [1.], 'sample@2': [2.]}):
            DB.save(pd.DataFrame({'secid': [600001], **values}), 'pred', 'strategy', 20240104)
            with self.assertRaisesRegex(ValueError, 'prediction column'):
                self.model.load_pred(20240104)
        self.notify.assert_not_called()

    def test_explicit_repair_is_exact_local_and_idempotent(self):
        from src.ops.model_management.prediction import repair_prediction_column
        from src.proj.db.io.dataframe import dfIOHandler

        self.seed('sample')
        before = dfIOHandler.load_polars(self.old)
        with self.assertRaises(FileNotFoundError):
            repair_prediction_column(self.model, 20240105)
        with patch.object(DB, 'load', side_effect=AssertionError('business mapper must not run')):
            self.assertTrue(repair_prediction_column(self.model, 20240104))
            self.assertFalse(repair_prediction_column(self.model, 20240104))
        self.assertFalse(self.new.exists())
        after = dfIOHandler.load_polars(self.old)
        self.assertEqual(before.dtypes, after.dtypes)
        self.assertTrue(before.rename({'sample': 'strategy'}).equals(after))
        self.notify.assert_not_called()

    def test_explicit_repair_refuses_mismatched_partitions_and_snapshots(self):
        from src.ops.model_management.prediction import repair_prediction_column

        DB.save(pd.DataFrame({'secid': [600001], 'sample': [0.2], 'date': [20240103]}),
                'pred', 'strategy', 20240104)
        original = self.old.read_bytes()
        with self.assertRaisesRegex(ValueError, 'date mismatch'):
            repair_prediction_column(self.model, 20240104)
        with patch('src.ops.model_management.prediction.snapshot_active', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'read snapshot'):
                repair_prediction_column(self.model, 20240104)
        self.assertEqual(self.old.read_bytes(), original)
        self.notify.assert_not_called()

    def test_nested_batches_flush_completed_writes_once_even_after_failure(self):
        from src.res.model.bindings import factories

        self.notify.side_effect = self.record_save
        pending = []

        @factories.batch_outputs
        def write():
            factories.services().saved(self.new)
            raise RuntimeError('later step failed')

        @production.batched
        def run():
            production.saved(self.old)
            write()

        with (patch.object(production, '_publisher_safe', return_value=(None, self.root)),
              patch.object(production, 'relative_path'),
              patch.object(production, '_publish_safe', side_effect=lambda queue, active: pending.append(list(queue))),
              self.assertRaisesRegex(RuntimeError, 'later step failed')):
            run()
        self.assertEqual(pending, [[(self.old, True), (self.new, True)]])
        self.assertIsNone(production._SAVES.get())
