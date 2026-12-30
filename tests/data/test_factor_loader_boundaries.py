"""Factor selection and maintenance use research handlers at their definition paths."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd


class FactorLoaderBoundaryTest(TestCase):
    def test_plain_readers_and_preprocessing_leave_research_unloaded(self):
        subprocess.run([sys.executable, '-c', """
import sys
from src.data.loader import BlockLoader, FrameLoader
from src.api.pkgs.preprocess import PreProcessorTask

assert 'src.res' not in sys.modules
from src.res.factor.loader.blocks import FactorLoader, FactorCategory1Loader
from src.data.loader import loader
from src.res.factor import loader as research

assert not hasattr(loader, 'FactorLoader')
assert research.FactorLoader is FactorLoader
assert not hasattr(loader, 'FactorCategory1Loader')
assert research.FactorCategory1Loader is FactorCategory1Loader
from src.data.preprocess import PrePros
processor = PrePros.get_processor('quality', 'fit', factor_loader=FactorCategory1Loader)
assert isinstance(processor.block_loaders()['factor'], FactorCategory1Loader)
assert 'src.res.factor.calculator' not in sys.modules
assert 'src.res.factor.defs' not in sys.modules
"""], cwd=Path(__file__).resolve().parents[2], check=True, timeout=60)

    def test_category_keeps_filters_and_calculator_read_policy(self):
        from src.res.factor.loader.blocks import FactorCategory1Loader
        from src.proj import CALENDAR, PATH
        from src.res.factor.calculator import FactorCalculator

        day = 20260413
        field = 'turn_1m'
        frame = pd.DataFrame({'secid': [2, 1], 'date': [day, day], field: [4., 3.]})
        calc = SimpleNamespace(factor_name=field, Loads=Mock(return_value=frame))
        empty = SimpleNamespace(factor_name='empty', Loads=Mock(return_value=pd.DataFrame()))
        with (TemporaryDirectory() as tmp, patch.object(PATH, 'factor', Path(tmp)),
              patch.object(CALENDAR, 'range', return_value=[day]) as calendar,
              patch.object(FactorCalculator, 'iter', return_value=iter([empty, calc])) as select):
            loader = FactorCategory1Loader('liquidity', normalize=True, fill_method='zero',
                                           selected_factors=[field], vb_level='never')
            block = loader.load(day, day)
        calendar.assert_called_once_with(day, day, 'td')
        select.assert_called_once_with(category0=loader.category0, category1='liquidity', selected_factors=[field])
        self.assertEqual(calc.Loads.call_args.kwargs, {'normalize': True, 'fill_method': 'zero'})
        self.assertEqual(list(calc.Loads.call_args.args[0]), [day])
        self.assertEqual(block.feature.tolist(), [field])
        self.assertEqual(block.secid.tolist(), [1, 2])
        self.assertEqual(block.values.flatten().tolist(), [3., 4.])

    def test_maintenance_checkpoint_uses_actual_sources(self):
        from src.data.preprocess.factor_sequence.provenance import component_paths
        from src.ops.maintenance_jobs import factor_sequence, sec_minute_downstream as minute_job
        from src.ops.maintenance_jobs.factor_sequence_repair import recovery as recovery_job, repair as repair_job

        self.assertTrue(callable(factor_sequence.build))
        self.assertTrue(callable(minute_job.rebuild_minute_consumers))
        self.assertEqual(component_paths()['repair.py'], Path(repair_job.__file__))
        self.assertEqual(component_paths()['recovery.py'], Path(recovery_job.__file__))
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / 'src'
            for folder in ('ops/maintenance_jobs/factor_sequence_repair', 'res/portfolio', 'res/risk', 'res/universe',
                           'res/core', 'res/model/config/factor_sequence'):
                code = src / folder / 'fixture.py'
                code.parent.mkdir(parents=True)
                before = repair_job.repair_source_digest(src)
                code.write_text('# changed implementation')
                self.assertNotEqual(before, repair_job.repair_source_digest(src), folder)
