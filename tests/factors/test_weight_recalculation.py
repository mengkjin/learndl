"""Recalculation preserves weight coverage and bypasses incremental cache hints."""
from contextlib import nullcontext
from types import SimpleNamespace
from typing import cast
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.proj import Dates
from src.res.factor.calculator import factor_calc, updater
from src.ops.tasks import update_records


class WeightRecalculationTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(factor_calc, 'output_lock', return_value=nullcontext()))

    def test_skip_never_calls_update_and_records_end_time(self):
        work = Mock()
        records: list[update_records._UpdateWrapperRecord] = []
        with patch.object(update_records, "_UpdateRecords", records):
            self.assertIsNone(update_records.wrap_update(work, "skip this", skip=True))
        work.assert_not_called()
        self.assertIsNotNone(records[0].end_time)

    def test_forced_jobs_ignore_the_incremental_empty_cache(self):
        calc = Mock()
        calc.target_dates.return_value = Dates([20261209])
        jobs = updater.BaseUpdateJobList("fixture")
        state = SimpleNamespace(jobs=jobs, name="fixture", update_type="stock", calculators=Mock(return_value=[calc]),
                                indent=1, vb_level=0, logger=Mock())
        record = Mock(valid_value=True, time_str="now")
        with patch.object(updater.DiskTTLCache, "get", return_value=record):
            updater.BaseFactorUpdater.collect_jobs(cast(updater.BaseFactorUpdater, state), 20261209, 20261209, overwrite=True)
        self.assertEqual(len(jobs), 1)
        record.put.assert_not_called()

    def test_weight_publish_preserves_earlier_and_later_dates(self):
        target = np.array([20261209])
        state = SimpleNamespace(
            update_calendar=SimpleNamespace(slice=Mock(return_value=target)),
            load_pooling_weight=Mock(return_value=pd.DataFrame(
                {"date": [20261208, 20261209, 20261210], "weight": [8, 0, 10]})),
            loaded_weight=object(),
            calc_pooling_weight=Mock(return_value=pd.DataFrame({"date": target, "weight": [9]})),
            db_key="fixture", factor_name="fixture", indent=0, vb_level=0,
        )
        with patch.object(factor_calc.DB, "save") as save:
            factor_calc.WeightedPoolingCalculator.update_all_pooling_weight(cast(factor_calc.WeightedPoolingCalculator, state), 20261209, True, start=20261209)
        frame = save.call_args.args[0]
        self.assertEqual(frame["weight"].tolist(), [8, 9, 10])
        self.assertNotIn("loaded_weight", vars(state))

    def test_incomplete_weights_do_not_replace_the_old_file(self):
        state = SimpleNamespace(
            update_calendar=SimpleNamespace(slice=Mock(return_value=np.array([20261209, 20261210]))),
            load_pooling_weight=Mock(return_value=pd.DataFrame({"date": [20261209], "weight": [4]})),
            calc_pooling_weight=Mock(return_value=pd.DataFrame({"date": [20261209], "weight": [9]})),
            db_key="fixture", factor_name="fixture", indent=0, vb_level=0,
        )
        with patch.object(factor_calc.DB, "save") as save:
            with self.assertRaisesRegex(ValueError, "Incomplete replacement weights"):
                factor_calc.WeightedPoolingCalculator.update_all_pooling_weight(cast(factor_calc.WeightedPoolingCalculator, state), 20261210, True, start=20261209)
        save.assert_not_called()

    def test_incomplete_schema_and_nonfinite_rows_never_replace_weights(self):
        state = SimpleNamespace(
            update_calendar=SimpleNamespace(slice=Mock(return_value=np.array([20261209]))),
            load_pooling_weight=Mock(return_value=pd.DataFrame(
                {"date": [20261209], "growth": [0.4], "value": [0.6]})),
            calc_pooling_weight=Mock(),
            db_key="fixture", factor_name="fixture", indent=0, vb_level=0,
        )
        for replacement, message in (
            ({"date": [20261209], "growth": [1.0]}, "Incomplete replacement"),
            ({"date": [20261209, 20261209], "growth": [0.5, 0.5], "value": [0.5, 0.5]}, "Incomplete replacement"),
            ({"date": [20261209], "growth": [np.nan], "value": [0.5]}, "Nonfinite replacement"),
        ):
            with self.subTest(message=message), patch.object(factor_calc.DB, "save") as save:
                state.calc_pooling_weight.return_value = pd.DataFrame(replacement)
                with self.assertRaisesRegex(ValueError, message):
                    factor_calc.WeightedPoolingCalculator.update_all_pooling_weight(
                        cast(factor_calc.WeightedPoolingCalculator, state), 20261209, True, start=20261209,
                    )
                save.assert_not_called()

    def test_incremental_weights_keep_legacy_columns_without_requiring_them_on_new_dates(self):
        old = pd.DataFrame({'date': [20261208], 'old_weight': [0.5], 'weight': [1.]})
        state = SimpleNamespace(
            update_calendar=SimpleNamespace(slice=Mock(return_value=Dates([20261208, 20261209]))),
            load_pooling_weight=Mock(return_value=old),
            calc_pooling_weight=Mock(return_value=pd.DataFrame({'date': [20261209], 'weight': [1.]})),
            db_key='fixture', factor_name='fixture', sub_factors=['weight'], indent=0, vb_level=0,
        )
        with patch.object(factor_calc.DB, 'save') as save:
            factor_calc.WeightedPoolingCalculator.update_all_pooling_weight(
                cast(factor_calc.WeightedPoolingCalculator, state), 20261209,
            )
        frame = save.call_args.args[0].set_index('date')
        self.assertEqual(frame.index.tolist(), [20261208, 20261209])
        self.assertEqual(frame.loc[20261208, 'old_weight'], 0.5)
        self.assertTrue(pd.isna(frame.loc[20261209, 'old_weight']))
