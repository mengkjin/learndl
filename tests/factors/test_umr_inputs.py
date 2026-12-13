"""Exercise one-date UMR input sharing and rolling semantics."""
from __future__ import annotations

import unittest
import weakref
from functools import partial
from threading import get_ident
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.data import DATAVENDOR
from src.res.factor.calculator.update_jobs import BaseUpdateJob, BaseUpdateJobList, UpdateJobDate
from src.res.factor.defs.stock.level1.behavior import _umr_inputs as umr


class UmrInputsTest(unittest.TestCase):
    def test_shared_risk_slice_matches_a_single_field_pivot(self):
        dates = [20250416, 20250417, 20250418, 20250421, 20250422]
        fields = {
            'date': [*dates, dates[-1]], 'secid': [1, 1, 2, 1, 1, 1],
            'turnover': [5., 6., np.nan, 1., 2., 4.],
            'true_range': [1., 2., 3., 4., 5., 6.],
        }
        frame = pd.DataFrame(fields)
        for field in set(umr.RISK_FIELDS) - set(fields):
            frame[field] = np.nan

        with (patch.object(DATAVENDOR.EXPO, 'get_risks', return_value=frame.pivot_table(
                  list(umr.RISK_FIELDS), 'date', 'secid')) as get_risks,
              patch.object(umr.DB, 'min_date', return_value=dates[0]),
              umr.shared_umr_inputs(dates[-1], ['umr_new_1m', 'umr_raw_1m'])):
            inputs = umr.umr_inputs(dates[-1], 1, 10, adjust_events=True)
            self.assertIs(inputs, umr.umr_inputs(dates[-1], 1, 10, adjust_events=False))
            short = frame.loc[frame['date'] >= dates[1]]
            for field in ('turnover', 'true_range'):
                assert_frame_equal(inputs.risks(field, dates[1]), short.pivot_table(field, 'date', 'secid'))
            self.assertTrue(inputs.risks('ret_skewness', dates[1]).empty)
            get_risks.assert_called_once_with(dates[0], dates[-1], field=umr.RISK_FIELDS, pivot=True)

    def test_rolling_respects_missing_dates_and_security_boundaries(self):
        frame = pd.DataFrame({1: [8., 4., 4., np.nan, 9.], 2: [2., 3., np.inf, 8., 1.]})
        assert_frame_equal(umr.rolling_risk(frame, 2), frame.rolling(2).mean())
        assert_frame_equal(umr.rolling_risk(frame, 2, minimum=True), frame.rolling(2).min())

    def test_worker_releases_input_on_date_change_and_before_retry(self):
        dates = [20250421, 20250422]
        for threaded in (False, True):
            with self.subTest(threaded=threaded):
                previous: list[weakref.ReferenceType[umr._UmrInputs]] = []
                calls: list[tuple[int, str]] = []
                threads: list[int] = []

                def update(name: str, date: int, **kwargs) -> bool:
                    if name == 'other':
                        return True
                    active = umr._current_inputs.get()
                    self.assertIsNotNone(active)
                    assert active is not None
                    self.assertEqual(active.date, date)
                    self.assertIs(active, umr.umr_inputs(date, 1, 10, adjust_events=name == 'umr_new_1m'))
                    if previous and calls[-1][0] == date:
                        self.assertIs(active, previous[-1]())
                        self.assertEqual(get_ident(), threads[-1])
                    else:
                        self.assertTrue(all(ref() is None for ref in previous))
                        previous.append(weakref.ref(active))
                    job = (date, name)
                    done = job in calls or job != (dates[0], 'umr_new_1m')
                    calls.append(job)
                    threads.append(get_ident())
                    return done

                calculators = [
                    Mock(level=1, factor_name=name, update_day_factor=Mock(side_effect=partial(update, name)),
                         verify_publication=Mock(return_value=False))
                    for name in ('umr_raw_1m', 'umr_new_1m', 'other')
                ]
                jobs: list[BaseUpdateJob] = [UpdateJobDate(calc, date) for date in dates for calc in calculators]
                with patch.object(DATAVENDOR, 'data_storage_control'):
                    report = BaseUpdateJobList('test', jobs, multithreading=threaded, timeout=1).process()
                self.assertEqual(report['ok'], len(jobs))
                first, second = dates
                self.assertEqual([date for date, _ in calls], [first, first, second, second, first])
                self.assertTrue(all(ref() is None for ref in previous))
                timings = [sample for sample in report['timings'] if sample.key.family == umr.UMR_FAMILY.fingerprint]
                self.assertEqual([sample.key.members for sample in timings],
                                 [('umr_new_1m', 'umr_raw_1m'), ('umr_new_1m',)])
                self.assertEqual([sample.key.mode for sample in timings],
                                 ['thread' if threaded else 'serial', 'serial'])
