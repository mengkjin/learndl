"""Check lightweight catalog discovery and constructor resolution."""
from __future__ import annotations

import importlib
from inspect import isabstract
from pathlib import Path
import subprocess
import sys
import unittest

from src.res.algo.api import AlgoModule
from src.res.algo.registry import BOOST_MODULES, FACTOR_SEQUENCE_MODULES, NN_MODULES

ROOT = Path(__file__).resolve().parents[2]


class ModelRegistryTest(unittest.TestCase):
    def test_catalog_and_first_model_load_only_requested_dependencies(self):
        code = """
import importlib.abc
import sys

class BlockUnrelatedImports(importlib.abc.MetaPathFinder):
    blocked = {'torch', 'lightgbm', 'catboost', 'xgboost',
               'src.res.algo.nn.model.stock_jepa', 'src.res.algo.nn.model.resnet_transformer'}

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.blocked:
            raise AssertionError(fullname)

finder = BlockUnrelatedImports()
sys.meta_path.insert(0, finder)
from src.res.algo.api import AlgoModule
assert 'nn/gru' in AlgoModule.available_modules_str().splitlines()
assert 'boost/lgbm' in AlgoModule.available_modules_str().splitlines()
assert AlgoModule.is_valid('stock_jepa')
assert 'gru' in AlgoModule.available_modules('nn')
assert AlgoModule.module_type('lgbm') == 'boost'
assert 'src.res.algo.nn.model.RNN' not in sys.modules
finder.blocked.remove('torch')
assert AlgoModule.available_modules('nn')['gru'].__name__ == 'gru'
"""
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True,
                                text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_registered_constructor_is_concrete_and_matches_public_import(self):
        entries = {
            **{name: f'src.res.algo.nn.model.{path}' for name, path in NN_MODULES.items()},
            **{name: f'src.res.algo.nn.model.factor_sequence.{path}'
               for name, path in FACTOR_SEQUENCE_MODULES.items()},
            **{name: f'src.res.algo.boost.booster.{path}' for name, path in BOOST_MODULES.items()},
        }
        available = AlgoModule.available_modules()
        self.assertEqual(set(available), set(entries))
        for name, dotted in entries.items():
            with self.subTest(name=name):
                module, attribute = dotted.rsplit('.', 1)
                constructor = available[name]
                self.assertIs(constructor, getattr(importlib.import_module(module), attribute))
                self.assertFalse(isabstract(constructor))

    def test_public_api_examples_resolve_to_original_facades(self):
        from src.api.pkgs import DataAPI, FactorAPI, ModelAPI, TradingAPI

        for name, api in {'data': DataAPI, 'factor': FactorAPI,
                          'model': ModelAPI, 'trading': TradingAPI}.items():
            with self.subTest(api=api.__name__):
                self.assertIs(api, getattr(importlib.import_module(f'src.api.pkgs.{name}'), api.__name__))
