"""Exercise import boundaries and migrated trade-cache reads."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


class ImportBoundaryTest(unittest.TestCase):
    def fresh(self, code: str) -> None:
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT,
                                timeout=40, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_type_only_imports_in_a_fresh_process(self):
        self.fresh("""
import sys
from src.ops.tasks.contracts import RunStatus
from src.proj.core.literals import VerbosityLevel
assert RunStatus is not None and VerbosityLevel is not None
for name in ('src.proj.env.machine', 'src.ops.tasks.task', 'numpy', 'pandas', 'torch', 'psutil'):
    assert name not in sys.modules, name
""")

    def test_lazy_public_module_identity(self):
        self.fresh("""
import sys
from importlib import import_module
import src.proj
assert 'Base' in dir(src.proj)
assert 'src.proj.db' not in sys.modules
from src.proj import PATH
assert 'src.proj.db' not in sys.modules
from src.proj import Base
from src.proj.env.path import PATH as direct_path
assert Base is import_module('src.proj.bases')
assert PATH is direct_path
from src.shared.git import git_head
from src.shared.process import check_status
assert callable(git_head) and callable(check_status)
assert 'src.api.cli.ask' not in sys.modules
assert 'src.ops.terminal.shell' not in sys.modules
""")

    def test_model_endpoint_import_does_not_load_runtime(self):
        self.fresh("""
import sys
from src.api.pkgs import ModelAPI
assert ModelAPI is not None
for name in ('src.proj.db', 'src.res.model', 'torch', 'pandas'):
    assert name not in sys.modules, name
""")

    def test_data_factor_and_trading_api_imports_do_not_start_research(self):
        for names in ('DataAPI, FactorAPI, ModelAPI, TradingAPI', 'TradingAPI, ModelAPI, FactorAPI, DataAPI'):
            self.fresh(f"""
import sys
from src.api.pkgs import {names}
for name in ('torch', 'matplotlib', 'pandas', 'src.res.factor.analytic',
             'src.res.trading', 'src.ops.rollback.workflow', 'src.data.update'):
    assert name not in sys.modules, name
""")

    def test_watchdog_import_leaves_monitor_output_unloaded(self):
        self.fresh("""
import sys
from src.ops.watchdog import run_watchdog
assert run_watchdog is not None
assert 'src.api.task_monitor.output' not in sys.modules
""")

    def test_trade_access_does_not_load_the_vendor_or_tensor_containers(self):
        self.fresh("""
import sys
from src.data import TRADE
from src.data.loader.trade_data import TRADE as direct
assert TRADE is direct
for name in ('torch', 'src.data.loader.data_vendor', 'src.data.containers.data_block',
             'src.data.loader.financial_data'):
    assert name not in sys.modules, name
from src.data.loader import TRADE as loader_trade, BS, MKLINE
from src.data.loader.financial_data import BS as direct_bs
from src.data.loader.min_kline import MKLINE as direct_kline
assert (loader_trade, BS, MKLINE) == (TRADE, direct_bs, direct_kline)
""")

    def test_script_schema_does_not_import_execution_or_data_libraries(self):
        self.fresh("""
import sys
from src.ops.tasks.param_schema import ScriptParamSchema
from src.ops.tasks import ScriptHeader
assert ScriptHeader and ScriptParamSchema
for name in ('pandas', 'psutil', 'torch', 'src.ops.tasks.database',
             'src.ops.tasks.queue', 'src.ops.tasks.item', 'src.res'):
    assert name not in sys.modules, name
""")

    def test_viewing_project_instances_does_not_import_research_modules(self):
        self.fresh("""
import sys
from src.proj import Proj
assert Proj.instances.status() == {}
assert all(getattr(Proj.instances, name) is None for name in ('trainer', 'account', 'factor'))
assert 'trainer=None' in repr(Proj.instances)
assert 'src.res.model' not in sys.modules
assert 'src.res.factor' not in sys.modules
""")


    def test_instance_status_uses_the_same_loaded_objects(self):
        self.fresh("""
import sys
from types import SimpleNamespace
from src.proj import Proj

base = object()
derived = object()
factor = object()
account = object()
sys.modules['src.res.model.runtime.trainer.base_trainer'] = SimpleNamespace(
    BaseTrainer=SimpleNamespace(_trainer=base),
)
assert Proj.instances.trainer is base
cls = SimpleNamespace(_trainer=derived)
sys.modules['src.res.model.model_module.application.trainer'] = SimpleNamespace(ModelTrainer=cls)
sys.modules['src.res.factor.core.classes.stock_factor'] = SimpleNamespace(
    StockFactor=SimpleNamespace(_factor=factor),
)
sys.modules['src.res.factor.core.agency.portfolio_accountant'] = SimpleNamespace(
    PortfolioAccount=SimpleNamespace(_account=account),
)
assert Proj.instances.status() == {'trainer': derived, 'factor': factor, 'account': account}
cls._trainer = None
assert Proj.instances.trainer is base
""")

    def test_logging_and_model_name_enums_keep_data_imports_lazy(self):
        self.fresh("""
import sys
from unittest.mock import patch
from src.proj.bases import ModuleType, PortOptimProblem
from src.proj.bases.enums.research import ModuleType as DirectModuleType
assert ModuleType is DirectModuleType
from src.proj.log import Logger
from src.proj.log.display import Display
Logger.stdout('ordinary log', vb_level=0)
with patch.object(Display, 'raw_display') as display:
    Display.display('text')
    display.assert_called_once_with('text')
for name in ('pandas', 'pyarrow', 'matplotlib', 'src.proj.cal', 'torch'):
    assert name not in sys.modules, name
""")


class CacheReadTest(unittest.TestCase):
    def test_removed_keyword_rejected_before_reading(self):
        from src.proj import DB

        with patch('src.proj.db.interface.read_and_write.DBPath') as path:
            for load in (DB.loads, DB.loads_pl):
                for value in (True, False):
                    with self.subTest(load=load.__name__, value=value):
                        with self.assertRaisesRegex(TypeError, 'fill_datavendor was removed'):
                            load('trade', 'day', fill_datavendor=value)
            path.assert_not_called()

    def test_pandas_and_polars_fill_the_same_trade_cache_once(self):
        import pandas as pd
        import polars as pl

        from src.data.containers.data_block import DataBlock
        from src.data.loader.data_vendor import DATAVENDOR
        from src.proj import DB

        records = {'secid': [1], 'date': [20240102], 'close': [10.0]}
        for reader, load, frame in (
            ('loads', DataBlock.load_from_db_pandas, pd.DataFrame(records)),
            ('loads_pl', DataBlock.load_from_db_polars, pl.DataFrame(records)),
        ):
            with self.subTest(reader=reader):
                with patch.object(DB, reader, return_value=frame) as read_table, \
                     patch.object(DATAVENDOR, 'db_loads_callback') as fill:
                    block = load('trade', 'day', dates=[20240102])
                    read_table.assert_called_once()
                    self.assertNotIn('fill_datavendor', read_table.call_args.kwargs)
                    fill.assert_called_once()
                    self.assertIs(fill.call_args.args[0], frame)
                    self.assertEqual(fill.call_args.args[1:], ('trade', 'day'))
                    self.assertEqual(block.date.tolist(), [20240102])

    def test_source_first_date_is_recomputed(self):
        from src.data.update.custom.daily_risk import DailyRiskUpdater
        from src.proj import PATH

        with TemporaryDirectory() as directory, patch.object(PATH, 'db', Path(directory)):
            self.assertEqual(DailyRiskUpdater.effective_start_date(), 99991231)
            for date in (20210104, 20170103):
                day = PATH.db / 'DB_trade' / '5min' / str(date // 10000) / f'5min.{date}.feather'
                day.parent.mkdir(parents=True, exist_ok=True)
                day.touch()
                self.assertEqual(DailyRiskUpdater.effective_start_date(), date)
            day.unlink()
            self.assertEqual(DailyRiskUpdater.effective_start_date(), 20210104)


class ScriptDefaultTest(unittest.TestCase):
    def test_cli_reads_header_and_literal_defaults(self):
        from unittest.mock import patch

        from src.api.cli.ask import AskFlag, AskFor
        from src.api.cli.script_params import prompt_script_kwargs
        from src.proj.log import Logger
        from src.ops.tasks.param_schema import ScriptParamSchema

        source = """# parameters:
#   count:
#       desc: Count
#       type: int
#   limit:
#       desc: Limit
#       type: int
#       default: 7

def main(count=5, limit=8): pass
"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'sample.py'
            path.write_text(source)
            schema = ScriptParamSchema.from_source(path)
            assert schema is not None
            with (patch.object(AskFor, 'check_interactive', return_value=True),
                  patch.object(AskFor, 'Options', return_value=AskFlag('valid').set_result(['Run script'])),
                  patch.object(Logger, 'stdout')):
                self.assertEqual(prompt_script_kwargs(schema).result, {'count': 5, 'limit': 7})
