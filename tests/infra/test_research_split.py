"""Check dated models, canonical imports and application-owned factor testing."""
from __future__ import annotations

import ast
from graphlib import TopologicalSorter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import pickle
import subprocess
import sys
from types import SimpleNamespace
from typing import cast
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from src.proj import Dates
from src.res.core.dated import DatedModel
from tests.infra.test_package_boundaries import ROOT, imported_modules, runtime_imports

__all__ = ['DatedModelTest', 'ResearchSplitTest']


@dataclass
class _Day:
    date: int


class _History(DatedModel[_Day]):
    def __init__(self):
        super().__init__()
        self.loaded: list[int] = []

    def available_dates(self):
        return Dates([20240104, 20240105, 20240108])

    def load_day_model(self, date: int):
        self.loaded.append(date)
        return _Day(date)


class DatedModelTest(TestCase):
    def test_cold_warm_and_exact(self):
        days = _History()
        self.assertIsNone(days.get(20240103))
        self.assertIsNone(days.get(20240106, closest=False))
        self.assertTrue(days.has(20240105, closest=False))
        self.assertFalse(days.has(20240106, closest=False))
        self.assertFalse(days.has(20240103))
        self.assertEqual(days.loaded, [])
        cold = days.get(20240106)
        self.assertEqual(cold, _Day(20240105))
        self.assertIs(days.get_model(20240107), cold)
        self.assertIs(days.get(20240105), cold)
        self.assertEqual(days.loaded, [20240105])
        with patch.object(days, 'load_day_model', return_value=_Day(20240105)):
            with self.assertRaisesRegex(ValueError, '20240108'):
                days.get(20240108)
        self.assertNotIn(20240108, days.models)

    def test_open_bounds_duplicates_and_absent_partitions(self):
        days = _History().load_models([20240104, 20240105, 20240105, 20240106], start=20240105)
        self.assertEqual(days.loaded, [20240105])
        days.load_models(end=20240105).load_models([]).load_models(20240108)
        self.assertEqual(days.loaded, [20240105, 20240104, 20240108])
        self.assertEqual(_History().load_models().loaded, [20240104, 20240105, 20240108])

    def test_risk_window_and_concurrent_cold_reads(self):
        from src.res.risk.risk_model import RISK_MODEL, Rmodel

        def load(date: int):
            result = object.__new__(Rmodel)
            result.date = date
            return result

        risk = RISK_MODEL
        with (patch.object(risk, 'models', {}), patch.object(risk, 'CACHE_DAYS', 2),
              patch.object(risk, 'available_dates', return_value=_History().available_dates()),
              patch.object(risk, 'load_day_model', side_effect=load) as loader):
            risk.load_models()
            self.assertEqual(loader.call_count, 2)
            self.assertEqual(risk.get(20240104).date, 20240104)
            self.assertEqual(risk.get(20240108).date, 20240108)
            self.assertNotIn(20240105, risk.models)
            with ThreadPoolExecutor(4) as executor:
                results = list(executor.map(risk.get, [20240106, 20240105] * 10))
            self.assertEqual(loader.call_count, 4)
            self.assertEqual(results[0].date, 20240105)
            self.assertTrue(all(x is results[0] for x in results))
            self.assertEqual(len(risk), 2)
            risk.load_models([20240108, 20240105])
            risk.get(20240108)
            risk.load_models([20240105, 20240104])
            self.assertEqual(list(risk.models), [20240104, 20240105])
            risk.load_models([20240104, 20240108])
            self.assertEqual(list(risk.models), [20240104, 20240108])

    def test_no_implicit_risk_read_and_alpha_identity(self):
        from src.res.core import AlphaModel, Amodel
        from src.res.factor.core.classes.stock_factor import StockFactor
        from src.res.risk import RISK_MODEL

        with patch.object(RISK_MODEL, 'load_models') as preload:
            factor = object.__new__(StockFactor)
            self.assertIs(factor.risk_model(load=False), RISK_MODEL)
            preload.assert_not_called()
        self.assertEqual(Amodel.__module__, 'src.res.core.alpha')
        self.assertIs(pickle.loads(pickle.dumps(Amodel)), Amodel)
        empty = AlphaModel()
        self.assertTrue(empty.get(20240102).empty)
        daily = Amodel(20240105, np.array([0.75]), np.array([1]))
        collection = daily.to_alpha_model()
        self.assertIs(collection.get(20240106), daily)
        self.assertTrue(collection.get(20240106, closest=False).empty)


class ResearchSplitTest(TestCase):
    def test_stored_factor_preserves_stage_dates_and_options(self):
        from src.api.pkgs.factor import test_stored_factor
        from src.res.factor.calculator import FactorCalculator
        from src.res.model.training.trainer import ModelTrainer

        calc = cast(type[FactorCalculator], SimpleNamespace(factor_name='sample', stored_dates=_History().available_dates))
        with patch.object(ModelTrainer, 'test_factor') as test:
            test_stored_factor(calc, 20240105, 20240109, resume=1, test_plot=False)
            test.assert_called_once_with('sample', start=20240105, end=20240108, stage=False,
                                         resume=1, test_plot=False)
            with self.assertRaisesRegex(ValueError, 'No stored dates'):
                test_stored_factor(calc, 20230101, 20230131)
            self.assertEqual(test.call_count, 1)

    def test_only_selected_callback_is_loaded(self):
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from src.res.model.data import DataModule
assert 'src.res.model.training' not in sys.modules
from src.res.model.training import ModelTrainer
assert 'src.res.model.callback' not in sys.modules
from src.res.model.callback import ConsolidateCallBack
assert ConsolidateCallBack.get_callback_class('EarlyStoppage').__name__ == 'EarlyStoppage'
for package in ('src.res.model.callback.test.detail', 'src.res.factor', 'src.res.model.experiment'):
    assert package not in sys.modules, package
"""], cwd=ROOT, check=True, timeout=60)

    def test_no_reverse_imports_or_internal_compatibility_paths(self):
        for folder, forbidden in (
            ('core', ('src.res.factor', 'src.res.model', 'src.res.portfolio', 'src.res.risk',
                      'src.res.derived', 'src.res.universe', 'src.ops')),
            ('factor', ('src.res.model', 'src.res.model.identity.names')),
            ('universe', ('src.res.portfolio',)),
            ('experimental/gp', ('src.res.experimental.rl',)),
            ('experimental/rl', ('src.res.experimental.gp',)),
            ('model/config', ('src.res.model.experiment', 'src.res.model.training', 'src.res.model.lifecycle')),
            ('model/data', ('src.res.model.experiment', 'src.res.model.training')),
            ('model', ('src.res.model.runtime', 'src.res.model.model_module')),
        ):
            for path in (ROOT / 'src/res' / folder).rglob('*.py'):
                for node in runtime_imports(ast.parse(path.read_bytes())):
                    for name in imported_modules(path, node):
                        self.assertFalse(any(name == x or name.startswith(x + '.') for x in forbidden),
                                         f'{path.relative_to(ROOT)} imports {name}')

    def test_model_operations_are_bound_only_at_composition(self):
        model = ROOT / 'src/res/model'
        for path in model.rglob('*.py'):
            if path == model / 'composition.py':
                continue
            for node in runtime_imports(ast.parse(path.read_bytes())):
                for name in imported_modules(path, node):
                    self.assertFalse(name == 'src.ops' or name.startswith('src.ops.'),
                                     f'{path.relative_to(ROOT)} imports {name}')

    def test_experiments_have_independent_imports_and_no_old_packages(self):
        subprocess.run([sys.executable, '-B', '-c', """
import importlib.util
import sys
import src.res.experimental
assert not any(name.startswith('src.res.experimental.') for name in sys.modules)
assert importlib.util.find_spec('src.res.gp') is None
assert importlib.util.find_spec('src.res.rl_experimental') is None
from src.res.experimental.rl import PanelData
assert 'src.res.experimental.gp' not in sys.modules
assert 'stable_baselines3' not in sys.modules
"""], cwd=ROOT, check=True, timeout=60)

    def test_research_root_contains_only_domain_packages(self):
        root = ROOT / 'src/res'
        self.assertEqual([p.name for p in root.glob('*.py')], ['__init__.py'])
        for folder in ('model/runtime', 'model/model_module', 'factor/fmp', 'factor/risk',
                       'factor/core/agency', 'model/workflow/model_management', '../data/update/custom'):
            self.assertFalse(list((root / folder).rglob('*.py')), folder)

    def test_research_imports_are_acyclic_including_function_bodies(self):
        """Resolve relative imports and submodules, excluding type checks and demos."""
        files = {
            '.'.join(p.relative_to(ROOT).with_suffix('').parts).removesuffix('.__init__'): p
            for p in (ROOT / 'src/res').rglob('*.py')
        }
        graph: TopologicalSorter[str] = TopologicalSorter()
        domains: TopologicalSorter[str] = TopologicalSorter()
        for module, path in files.items():
            graph.add(module)
            for node in runtime_imports(ast.parse(path.read_bytes())):
                for base in imported_modules(path, node):
                    targets = {base}
                    if isinstance(node, ast.ImportFrom) and node.module:
                        targets = {
                            child if (child := f'{base}.{name.name}') in files else base
                            for name in node.names
                        }
                    for target in targets.intersection(files):
                        graph.add(module, target)
                        source_domain = module.split('.')[2:3]
                        target_domain = target.split('.')[2:3]
                        if source_domain and target_domain and source_domain != target_domain:
                            domains.add(source_domain[0], target_domain[0])
        graph.prepare()
        domains.prepare()
