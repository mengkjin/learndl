"""Verify research entry points in clean interpreters without timing thresholds."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from unittest import TestCase

__all__ = ['ResearchColdStartTest']


class ResearchColdStartTest(TestCase):
    def _run(self, code: str):
        subprocess.run(
            [sys.executable, '-B', '-c', code], check=True,
            cwd=Path(__file__).resolve().parents[2], timeout=60,
        )

    def test_config_and_update_entry_do_not_allocate_training_dependencies(self):
        self._run("""
import sys
from src.res.model.config import ModelConfig
from src.res.model.core.model_path import ModelPath
from src.res.model.workflow.model_update import scan_model_updates
assert ModelPath('nn@gru@sample').model_module == 'gru'
assert callable(ModelConfig) and callable(scan_model_updates)
assert not {'torch', 'scipy', 'matplotlib', 'src.res.model.training', 'src.res.model.data',
            'src.res.model.prediction', 'src.res.model.callback'} & sys.modules.keys()
""")

    def test_positions_membership_and_trading_load_only_needed_dependencies(self):
        self._run("""
import sys
from src.res import trading, universe
assert not {'numpy', 'pandas', 'polars', 'torch', 'scipy', 'matplotlib'} & sys.modules.keys()

from src.res.portfolio import Port
assert not Port.none_port(20240102)
assert not {'src.data.loader', 'polars', 'torch'} & sys.modules.keys()

from src.res.portfolio import Universe
assert issubclass(Universe, universe.UniverseMembers)
assert 'src.res.portfolio.portfolio' not in sys.modules
for package in (trading, universe):
    for name in package.__all__:
        assert name in dir(package) and isinstance(getattr(package, name), type), name
for name in ('torch', 'matplotlib', 'scipy', 'src.data.loader', 'src.res.portfolio.construction',
             'src.res.trading.analysis', 'src.res.portfolio.analytics', 'src.res.factor.alpha_source'):
    assert name not in sys.modules, name

track = trading.TrackingPort('cold_start_probe', 'factor@df_scores_v3')
assert isinstance(track.Universe, Universe)
assert not {'torch', 'matplotlib', 'scipy', 'src.res.portfolio.construction.builder'} & sys.modules.keys()

from src.res.trading.trading_port import TASK_LIST
assert [task.task_name() for task in TASK_LIST] == [
    'frontface', 'perf_curve', 'perf_excess', 'drawdown', 'perf_year',
]
""")

    def test_gp_registration_survives_deferred_imports(self):
        self._run("""
import sys
from src.res.experimental import gp
from src.res.experimental.gp import func, main, util
assert callable(main) and gp.main is main
assert not {'deap', 'torch', 'scipy', 'numpy', 'pandas', 'src.res.experimental.gp.func.primas'} & sys.modules.keys()

primas = func.primas
names = primas.all_prim_names()
assert len(names) == 49 and set(names) == set(primas.__all__) - {'PrimTool', 'all_prim_names'}
assert 'deap' not in sys.modules
for name in ('GeneticProgramming', 'gpGenerator', 'gpInput'):
    assert getattr(gp, name) is getattr(util, name), name
assert all(callable(getattr(util, name)) for name in util.__all__)
assert primas.all_prim_names() == names
assert gp.main is main
""")
