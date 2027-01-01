"""Track mixed production history without admitting it as a clean return generation."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.ops.worklist_evidence import _summary
from src.proj import DB, Dates
from src.res.factor.calculator import publication
from src.res.factor.calculator.factor_storage import load_stats
from src.res.model.analytic.compare import CompareConfig
from src.res.model.analytic.compare.inputs import load_inputs
from src.res.model.callback.test.detail import DetailedAlphaAnalysis
from src.res.model.experiment.factor_sequence.pipeline import compare
from src.res.model.workflow.model_update import _metric_gaps
from src.shared.model_report import DETAIL_REPORT, ReportReader, write_report
from src.shared.numeric.return_version import MIXED_RETURN_VERSION, RETURN_VERSION, report_return_version, require_current_returns

__all__ = []


class ReturnIsolationTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / 'results' / DETAIL_REPORT
        self.path.parent.mkdir()
        self.curve = pd.DataFrame({'date': [20241202, 20241203], 'factor_name': 'best',
                                   'benchmark': 'market', 'ic': [.1, .2]})

    def report(self, path: Path, version: str | None):
        frames = {'factor@ic_curve': self.curve}
        if version is not None:
            frames['return_version'] = pd.DataFrame({'return_version': [version]})
        write_report(path, frames)

    def test_stats_incremental_and_rollback(self):
        calc = Mock(db_key='demo', factor_name='demo', indent=0, vb_level=0)
        dates = Dates([20241203])
        calc.stats_target_dates.return_value = {'daily': dates, 'weekly': dates}
        fresh = pd.DataFrame({'date': [20241203], 'ic': [.2]})
        calc.Factor.return_value.daily_stats.return_value = fresh
        calc.Factor.return_value.weekly_stats.return_value = fresh
        old = pd.DataFrame({'date': [20241202], 'ic': [.1]})
        current = old.assign(return_version=RETURN_VERSION)
        for period in ('daily', 'weekly'):
            with (patch.object(DB, 'path', return_value=self.root / period),
                  patch.object(DB, 'load') as load, patch.object(DB, 'save', return_value=True) as save):
                for history in (old.assign(return_version='v1'), old.assign(return_version='corrupt')):
                    load.return_value = history
                    with self.assertRaisesRegex(ValueError, 'return_version'):
                        load_stats(period, 'demo')
                    for overwrite in (False, True):
                        with self.assertRaisesRegex(ValueError, 'return_version'):
                            publication.publish_stats(calc, period, dates, overwrite=overwrite)
                    save.assert_not_called()
                load.return_value = current
                publication.publish_stats(calc, period, dates)
                after = save.call_args.args[0]
                self.assertEqual(after.date.tolist(), [20241202, 20241203])
                self.assertEqual(after.return_version.tolist(), [RETURN_VERSION] * 2)
                load.return_value = after
                publication.publish_stats(calc, period, dates, overwrite=True)
                pd.testing.assert_frame_equal(save.call_args.args[0], after)
                load.return_value = old
                pd.testing.assert_frame_equal(load_stats(period, 'demo'), old)
                publication.publish_stats(calc, period, dates)
                mixed = save.call_args.args[0]
                self.assertTrue(pd.isna(mixed.return_version.iloc[0]))
                self.assertEqual(mixed.return_version.iloc[1], RETURN_VERSION)
                self.assertEqual(mixed.ic.tolist(), [.1, .2])
                load.return_value = mixed
                pd.testing.assert_frame_equal(load_stats(period, 'demo'), mixed)
                with self.assertRaisesRegex(ValueError, 'return_version'):
                    require_current_returns(mixed, 'isolated')
                publication.publish_stats(calc, period, dates, overwrite=True)
                pd.testing.assert_frame_equal(save.call_args.args[0], mixed)
                replaced = publication.merge_stats(mixed, old.assign(ic=.4), 'demo')
                self.assertEqual(replaced.ic.tolist(), [.4, .2])
                require_current_returns(replaced, 'demo')
                with self.assertRaisesRegex(ValueError, 'return_version'):
                    publication.merge_stats(old, fresh.assign(return_version='unknown'), 'demo')

    def test_legacy_report_can_resume_but_cannot_claim_current_returns(self):
        new = self.root / 'new.tar'
        self.report(new, RETURN_VERSION)
        config = CompareConfig(templates=('ic',))
        callback = Mock(spec=DetailedAlphaAnalysis)
        callback.path_result_data = self.path
        callback.snap_folder = self.root / 'snapshot/detailed_alpha'
        callback.config = Mock(Param={})
        callback._versioned_results.side_effect = lambda: DetailedAlphaAnalysis._versioned_results(callback)
        from contextlib import nullcontext
        callback.analysis_scope.return_value = nullcontext()
        callback.test_results = {'factor@ic_curve': self.curve.assign(ic=.3)}
        cfg = Mock(Param={}, callbackes=['DetailedAlphaAnalysis'], callback_kwargs={})
        for version in ('v1', None, MIXED_RETURN_VERSION):
            self.report(self.path, version)
            before = self.path.read_bytes()
            for partial in (None, []):
                with self.assertRaisesRegex(ValueError, 'return_version'):
                    load_inputs([self.path, new], config, diagnostics=partial)
            with patch.object(cfg, 'Param', {'input.factor_sequence.dataset': 'dataset'}):
                with self.assertRaisesRegex(ValueError, 'FactorSeq|return_version'):
                    _metric_gaps(cfg, self.root, [20241202], {}, 20241231)
            if version == 'v1':
                with self.assertRaisesRegex(ValueError, 'return_version'):
                    DetailedAlphaAnalysis.repair_factor_metrics(callback, np.array([20241202]))
                callback.factor_test.assert_not_called()
                self.assertEqual(before, self.path.read_bytes())
                with self.assertRaisesRegex(ValueError, 'return_version'):
                    _metric_gaps(cfg, self.root, [20241202], {}, 20241231)
            else:
                self.assertEqual(_metric_gaps(cfg, self.root, [20241202], {}, 20241231), [])
                DetailedAlphaAnalysis.repair_factor_metrics(callback, np.array([20241202]))
                with ReportReader(self.path) as reader:
                    self.assertEqual(report_return_version(reader), MIXED_RETURN_VERSION)
            group = Mock()
            group.__getitem__ = Mock(return_value={'demo': {'report': str(self.path), 'reason': 'verified'}})
            with self.assertRaisesRegex(ValueError, 'return_version'):
                _summary(group)
        self.report(self.path, RETURN_VERSION)
        self.assertEqual(len(load_inputs([self.path, new], config)), 2)
        DetailedAlphaAnalysis.repair_factor_metrics(callback, np.array([20241202]))
        with ReportReader(self.path) as reader:
            self.assertEqual(report_return_version(reader), RETURN_VERSION)
            self.assertEqual(reader.table('factor@ic_curve').ic.tolist(), [.3, .3])

    def test_factor_sequence_legacy_input(self):
        (self.root / 'runs.json').write_text('[{"status":"passed"}]')
        np.savez(self.root / 'realized_returns.npz', values=[1.])
        with self.assertRaisesRegex(ValueError, 'return_version'):
            compare(self.root)
