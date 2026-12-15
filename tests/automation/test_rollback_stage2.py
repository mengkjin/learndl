"""Run the unified rollback entry point against an isolated local data revision."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from hashlib import file_digest
from inspect import unwrap
import json
import os
from pathlib import Path
import runpy
from shutil import copyfile
from typing import Literal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

from src.api.interactive.widgets import ParamInputsForm
from src.api.pkgs.data import DataAPI
from src.api.pkgs.update import UpdateAPI
from src.automation.scheduling import channels, priority, rollback_control
from src.automation.scheduling.autofix_store import Store, initialize
from src.data import DATAVENDOR
from src.data.containers.data_block import DataBlock
from src.data.preprocess.resume_window import read_window
from src.data.update.custom.multi_kline import nday_kline
from src.data.util.prices import adjusted
from src.proj import CALENDAR, DB, MACHINE, PATH
from src.proj.db.interface.db_path import DBPath
from src.res.algo import AlgoModule
from src.res.factor.fmp import annual_inputs as annual
from src.res.model.runtime.config import ModelConfig
from src.res.model.runtime.storage.checkpoint import Checkpoint
from src.res.model.runtime.storage.deposition import Deposition
from src.tasks.recorder import BackendTaskRecorder
from src.tasks.script import iter_runnable_scripts
from src.tasks.task import TaskDatabase, TaskQueue
from src.workflows import rollback, rollback_affiliated, rollback_preprocess, rollback_sources
from src.workflows.rollback_transaction import RollbackStage

_DAYS = (20261211, 20261214, 20261215)
_DAILY = tuple(sorted(rollback_sources._DAILY))
_INDEX = 'index_daily/000300.SH'
_ZX = rollback_sources._ZX_DAILY
_ZX_CODE = 'CI005001.CI'
_RETIRED_ZX_CODE = 'CI005002.CI'
_REPORT_DATE = 20261212
_STATEMENT_DATE = 20260930
_MODES: tuple[Literal['fit', 'predict'], ...] = ('fit', 'predict')
_CODES = np.asarray([1, 2])
_FRAME = pd.DataFrame({'secid': _CODES, 'close': [2., 3.], 'warnst': False})


def _quotes(close: float) -> pd.DataFrame:
    return pd.DataFrame({'secid': _CODES, 'preclose': 10., 'pctchange': close - 10., 'volume': 100.,
                         'amount': 1000., 'turn_tt': 1., 'turn_fl': 2., 'turn_fr': 2.,
                         'adjfactor': 1., **dict.fromkeys(adjusted.PRICE_COLS, close)})


def _daily_raw(table: str, close: float) -> pd.DataFrame:
    if table == 'trade/day':
        return _quotes(close)
    return _FRAME.assign(
        close=close, circ_mv=1000., total_mv=1000., float_share=100., buy_elg_vol=5., buy_lg_vol=5.,
        up_limit=20., down_limit=5.,
        **{f'{side}_{size}_amount': 10. for side in ('buy', 'sell') for size in ('sm', 'md', 'lg', 'elg')},
    )


class _Processor:
    key = 'y'
    predict_start = -2
    hist_end = 20161231
    DateChunkYears = 0
    ChunkFillNan = None
    load_end = _DAYS[-1]

    def __init__(self, frame: Literal['fit', 'predict']):
        self.frame = frame
        self.load_start = _DAYS[0]

    def load_with_extension(self, *, reconstruct: bool) -> DataBlock:
        assert reconstruct
        return self.pre_process(start=self.load_start, end=self.load_end)

    def pre_process(self, *, start: int, end: int) -> DataBlock:
        dates = np.asarray([d for d in _DAYS if start <= d <= end])
        rows = [DB.load('trade', '5day', int(date), vb_level='never')['close'].to_numpy() for date in dates]
        values = torch.as_tensor(np.stack(rows, axis=1), dtype=torch.float32).reshape(2, -1, 1, 1)
        return DataBlock(values, _CODES, dates, np.array(['label_fixture']))


@contextmanager
def _environment(base: Path):
    config = {'scheduler_version': 3, 'rollback_admission': 1}
    locations = {'data': base / 'data', 'db': base / 'data' / 'db', 'datablock': base / 'data' / 'blocks',
                 'interim': base / 'data' / 'interim', 'export': base / 'data' / 'export'}
    with ExitStack() as patches:
        for name, path in locations.items():
            patches.enter_context(patch.object(PATH, name, path))
        for name in ('channels', 'config', 'priority'):
            patches.enter_context(patch(f'src.automation.scheduling.{name}.installed_config', return_value=config))
        for name in ('reconcile', 'current'):
            patches.enter_context(patch(f'src.automation.scheduling.install_request.{name}', return_value={}))
        patches.enter_context(patch('src.automation.scheduling.install_flow.check_business_tasks'))
        patches.enter_context(patch('src.automation.scheduling.maintenance_gate._script_code_lease',
                                    side_effect=nullcontext))
        patches.enter_context(patch('src.automation.scheduling.training_maintenance.runtime_dir',
                                    return_value=base / 'runtime'))
        patches.enter_context(patch.object(rollback_control, 'state_dir', return_value=base / 'control'))
        patches.enter_context(patch('src.data.download.tushare.basic.backup_data.path_bak_record',
                                    base / 'fallback-records'))
        patches.enter_context(patch.object(MACHINE, 'updatable', True))
        patches.enter_context(patch.object(CALENDAR, 'update_to', return_value=_DAYS[-1]))
        tables = {name: rollback_sources._Table('date') for name in _DAILY}
        tables[_INDEX] = rollback_sources._Table('series', 'trade_date')
        tables[_ZX] = rollback_sources._Table('date')
        tables['trade/5min'] = rollback_sources._Table('date')
        tables['financial/balance'] = rollback_sources._Table('fina', 'f_ann_date')
        tables['analyst/report'] = rollback_sources._Table('rolling')
        patches.enter_context(patch.object(rollback_sources, '_tables', return_value=tables))
        for name in ('market_factor_stage', 'stock_factor_stage', 'pooling_factor_stage', 'factor_stats_stage'):
            patches.enter_context(patch.object(rollback, name, return_value=None))
        for updater in (rollback.StockFactorUpdater, rollback.PoolingFactorUpdater):
            patches.enter_context(patch.object(updater, 'calculators', return_value=[]))
        for name in ('listing_price_stage', 'risk_model_stage', 'label_stage'):
            # The production implementations have independent clean-reference tests.
            def fixture_stage(window, *args, stage_name=name):
                key = stage_name.removesuffix('_stage')
                path = DB.path('models', key, _DAYS[-1])

                def write() -> None:
                    frame = DB.load('trade', 'day', _DAYS[1], vb_level='never')
                    DB.save(frame, 'models', key, _DAYS[-1], vb_level='never')

                def verify() -> None:
                    assert pd.read_feather(path)['close'].eq(12.).all()

                return RollbackStage(key, (path,), write, verify)
            patches.enter_context(patch.object(rollback, name, side_effect=fixture_stage))
        patches.enter_context(patch.object(rollback_affiliated, 'calc_week_rank_loser', return_value=_FRAME))
        patches.enter_context(patch.object(rollback_affiliated.CustomIndex, 'iter_custom_indices', return_value=iter(())))
        patches.enter_context(patch.object(rollback_affiliated.Alpha158Updater, 'START_DATE', _DAYS[-1] + 1))
        patches.enter_context(patch.object(rollback_affiliated, 'min_dates', return_value=[]))
        patches.enter_context(patch.object(rollback_affiliated.Universe, 'get_universe_df', return_value=_FRAME))
        patches.enter_context(patch.object(annual.UniverseExclusions, 'append_exclusions'))
        patches.enter_context(patch.object(annual.UniverseExclusions, 'prepare_warnst'))
        patches.enter_context(patch.object(annual.DATAVENDOR.INFO, 'iter_daily_industry', side_effect=lambda dates: (
            (date, pd.DataFrame({'indus': ['A', 'B']}, index=pd.Index(_CODES, name='secid'))) for date in dates
        )))
        patches.enter_context(patch.object(rollback_preprocess.PrePros, 'enabled_keys', return_value=['y', 'minc', 'mincr', '15m', '30m']))
        patches.enter_context(patch.object(rollback_preprocess.PrePros, 'get_processor',
                                            side_effect=lambda key, frame: _Processor(frame)))
        hierarchy = 'src.workflows.rollback_export.StockFactorHierarchy'
        patches.enter_context(patch(f'{hierarchy}.factor_table_paths', return_value=(
            base / 'data' / 'factor.csv', base / 'mirror' / 'factor.csv',
        )))
        patches.enter_context(patch(f'{hierarchy}.full_factor_table', side_effect=lambda: pd.DataFrame({
            'factor_name': ['fixture_close'],
            'last_value': [DB.load('trade', '5day', _DAYS[1], vb_level='never')['close'].iloc[0]],
        })))
        DBPath.instance_cache.clear()
        DATAVENDOR.clear_all()
        try:
            yield
        finally:
            DATAVENDOR.clear_all()
            DBPath.instance_cache.clear()


def _setup(base: Path) -> None:
    (base / 'data').mkdir(parents=True)
    directory = base / 'control'
    initialize(directory, base / 'checkout')
    store = Store(directory)
    priority.initialize(store)
    channels.initialize(store)
    calendar_source = DB.path('information', 'calendar')
    with _environment(base):
        calendar = DB.path('information', 'calendar')
        calendar.parent.mkdir(parents=True, exist_ok=True)
        copyfile(calendar_source, calendar)
        for day, close in zip(_DAYS, (10., 11., 14.), strict=True):
            for table in _DAILY:
                source, key = table.split('/')
                DB.save(_daily_raw(table, close), source, key, day, vb_level='never')
            DB.save(_quotes(close)[['secid', *adjusted.PRICE_COLS]], 'trade', 'adjprice', day, vb_level='never')
            for length in (5, 10, 20):
                DB.save(nday_kline(day, length), 'trade', f'{length}day', day, vb_level='never')
            DB.save(_FRAME, 'universe', 'top-1000', day, vb_level='never')
        index = pd.DataFrame({'trade_date': [*_DAYS, 20261216], 'close': [15., 16., 17., 18.]})
        index_source, index_key = _INDEX.split('/')
        DB.save(index, index_source, index_key, vb_level='never')
        DB.save(index.assign(ts_code=_ZX_CODE), 'index_daily', _ZX_CODE, vb_level='never')
        DB.save(index.iloc[:2].assign(ts_code=_RETIRED_ZX_CODE), 'index_daily', _RETIRED_ZX_CODE,
                vb_level='never')
        prior_balance = pd.DataFrame({'secid': [1, 2], 'ann_date': _DAYS[0],
                                      'f_ann_date': [_DAYS[0], _REPORT_DATE], 'total_assets': [100., 200.]})
        DB.save(prior_balance, 'financial', 'balance', _STATEMENT_DATE, vb_level='never')
        for day in _DAYS[:2]:
            record = rollback_sources.TSBackUpDataTransform().path_record(day)
            record.parent.mkdir(exist_ok=True)
            record.touch()
        annual.rebuild()
        PATH.datablock.mkdir()
        for mode in _MODES:
            block = _Processor(mode).load_with_extension(reconstruct=True)
            block.set_flags(category='preprocess', preprocess_key='y', frame=mode).save_dump()
        p = DataBlock.path_raw('trade', 'day', dump_suffix='.feather', find_if_not_exists=False)
        p.parent.mkdir(parents=True)
        p.write_bytes(b'prior raw cache revision')
        for export in (base / 'data' / 'factor.csv', base / 'mirror' / 'factor.csv'):
            export.parent.mkdir(parents=True, exist_ok=True)
            export.write_text('factor_name,last_value\nfixture_close,11\n')
    bundle = base / 'bundle'
    (bundle / 'files').mkdir(parents=True)
    manifest = {'version': 1, 'trusted': _DAYS[0], 'cutoff': _DAYS[-1], 'retained': [], 'files': []}
    updates: list[tuple[str, int | None, pd.DataFrame]] = [(t, d, _daily_raw(t, c)) for t in _DAILY for d, c in zip(_DAYS[1:], (12., 16.), strict=True)]
    updates.append((_INDEX, None, pd.DataFrame({'trade_date': _DAYS[1:], 'close': [19., 20.]})))
    updates.extend((_ZX, day, pd.DataFrame({'trade_date': [day], 'ts_code': _ZX_CODE, 'close': close}))
                   for day, close in zip(_DAYS[1:], (21., 28.), strict=True))
    for day in _DAYS[1:]:
        bars = pd.DataFrame({'secid': np.repeat(_CODES, 6), 'minute': np.tile(np.arange(6), 2),
                             'close': np.tile([10., 11., 12., 11., 12., 13.], 2),
                             'amount': 200., 'num_trades': 15})
        updates.append(('trade/5min', day, bars))
    updates.append(('financial/balance', _STATEMENT_DATE, pd.DataFrame({
        'secid': [2], 'ann_date': [_DAYS[0]], 'f_ann_date': [_REPORT_DATE], 'total_assets': [220.],
    })))
    updates.append(('analyst/report', _REPORT_DATE, pd.DataFrame({'secid': [1], 'report_date': [_REPORT_DATE]})))
    for number, (table, date, frame) in enumerate(updates):
        target = bundle / 'files' / f'{number}.feather'
        frame.to_feather(target)
        with target.open('rb') as stream:
            digest = file_digest(stream, 'sha256').hexdigest()
        manifest['files'].append({'table': table, 'date': date, 'file': str(target.relative_to(bundle)), 'sha256': digest})
    (bundle / 'manifest.json').write_text(json.dumps(manifest))


def _run(base: Path, crash: bool = False) -> None:
    with _environment(base), ExitStack() as patches:
        if crash:
            original_replace = os.replace

            def crash_after_data(src, dst, *args, **kwargs):
                original_replace(src, dst, *args, **kwargs)
                if Path(dst) == base / 'data' / 'blocks' / 'predict' / 'Y.mmap' / 'values' / 'data.bin':
                    os._exit(73)

            patches.enter_context(patch.object(rollback_preprocess.os, 'replace', side_effect=crash_after_data))
        entry = UpdateAPI if crash else DataAPI
        entry.rollback(_DAYS[0], source_bundle=str(base / 'bundle'))


def _resume_queued_rollback(base: Path) -> None:
    """Submit from the common script catalog and resume the interrupted frozen revision."""
    key = '1_autorun/3_rollback_update.py'
    with (_environment(base), patch.object(MACHINE, 'name', 'integration-fixture'),
          patch.object(PATH, 'runtime', base / 'runtime'),
          patch.object(TaskDatabase, 'get_db_path', return_value=base / 'tasks.db')):
        runner = next(runner for runner in iter_runnable_scripts() if runner.script_key == key)
        queue = TaskQueue('acceptance', task_db=TaskDatabase())
        item = runner.build_task(queue, mode='os', rollback_date=_DAYS[0], source_bundle=str(base / 'bundle'))
        saved, = queue.task_db.get_queue_tasks(queue.queue_id)
        assert saved.id == item.id and saved.status == 'starting'
        params = ParamInputsForm(key, []).cmd_to_param_values(saved.cmd)
        context = BackendTaskRecorder(parse_cli=False, task_id=item.id)
        with context:
            rollback_script = unwrap(runpy.run_path(str(runner.script))['main'])
            rollback_script(rollback_date=int(params['rollback_date']), source_bundle=params['source_bundle'])
        assert queue.task_db.check_task_status(item.id) == 'complete'


def _verify_recovered_model_checkpoint(base: Path) -> None:
    """Feed the corrected fit block into an archived model resume and verify disk checkpoint reads."""
    with _environment(base), ExitStack() as patches:
        for key, relative in (('model', 'models'), ('model_nn', 'models/nn'),
                              ('model_boost', 'models/boost'), ('model_st', 'models/st'),
                              ('lc_machine', 'local'), ('sched', 'schedule'), ('checkpoint', 'epochs')):
            folder = base / relative
            folder.mkdir(parents=True, exist_ok=True)
            patches.enter_context(patch.object(PATH, key, folder))
        source = PATH.sched / 'stage5_fixture.yaml'
        source.write_text('model.module: gru\ninput.data.types: day\n')
        original = ModelConfig(schedule_name=source.stem, stage=1, resume=0, selection=0,
                               short_test=False, vb_level='never').start_model()
        path = PATH.datablock / 'fit' / 'Y.mmap'
        fit = rollback_preprocess._open_mmap(path)
        assert fit.values[0, 1, 0, 0].item() == 12.
        original.update_data_param({'day': fit.values})
        net = AlgoModule.get_nn('gru', original.model_param[0], device='cpu')
        saved = original.base_path.full_path(0, _DAYS[0], 'best') / 'state_dict.pt'
        saved.parent.mkdir(parents=True)
        torch.save(net.state_dict(), saved)
        model_file = original.base_path.conf_file('model')
        old_config = yaml.safe_load(model_file.read_text())
        old_config.pop('callbacks.ActivationCheckpointing', None)
        model_file.write_text(yaml.safe_dump(old_config))
        archived_bytes = model_file.read_bytes()
        source.write_text(source.read_text() + 'train.max_epoch: 888\n')

        recovered = ModelConfig(original.base_path, schedule_name=source.stem, stage=1, resume=1, selection=0,
                                short_test=False, vb_level='never').start_model()
        recovered.update_data_param({'day': fit.values})
        assert recovered.is_resuming and recovered.max_epoch != 888
        assert archived_bytes == model_file.read_bytes()
        weights = Deposition(recovered.base_path).load_model(0, _DAYS[0]).load('state_dict')
        restored = AlgoModule.get_nn('gru', recovered.model_param[0], device='cpu', state_dict=weights)
        checkpoint = Checkpoint()
        checkpoint.new_model(0, _DAYS[1], 0, 0)
        checkpoint.buffer(1, state_dict=restored.state_dict())
        record = next(iter(checkpoint.epoch_maps.values()))
        record.future.result()
        record.state_dict = None
        for key, value in checkpoint.load(1).items():
            torch.testing.assert_close(net.state_dict()[key], value)


class UnifiedRollbackTest(unittest.TestCase):
    def test_clean_recompute_matches_crash_recovery(self) -> None:
        with TemporaryDirectory() as storage:
            root = Path(storage).resolve()
            clean, interrupted = root / 'clean', root / 'interrupted'
            for base in (clean, interrupted):
                _setup(base)
            _run(clean)
            predict_dir = interrupted / 'data' / 'blocks' / 'predict' / 'Y.mmap'
            old_data = (predict_dir / 'values' / 'data.bin').read_bytes()
            old_index = (predict_dir / 'index.pt').stat().st_ino
            child = subprocess.run(
                [sys.executable, '-c', 'from tests.automation.test_rollback_stage2 import Path, _run; '
                 'import sys; _run(Path(sys.argv[1]), crash=True)', str(interrupted)], timeout=60,
            )
            self.assertEqual(child.returncode, 73)
            self.assertNotEqual((predict_dir / 'values' / 'data.bin').read_bytes(), old_data)
            self.assertEqual((predict_dir / 'index.pt').stat().st_ino, old_index)
            control = interrupted / 'control'
            pending = rollback_control.request(control)
            self.assertIsNotNone(pending)
            assert pending is not None
            journal = control / 'rollback-journal' / pending.id
            manifest = json.loads((journal / 'plan.json').read_text())
            stages = [entry[0] for entry in manifest['stages']]
            fit = journal / str(stages.index('datablock-fit-y')) / 'receipt.json'
            predict = journal / str(stages.index('datablock-predict-y')) / 'receipt.json'
            checked = fit.read_bytes()
            self.assertEqual(json.loads(checked)['state'], 'verified')
            self.assertEqual(json.loads(predict.read_bytes())['state'], 'writing')
            bundle_manifest = interrupted / 'bundle' / 'manifest.json'
            frozen = bundle_manifest.read_bytes()
            bundle_manifest.write_bytes(frozen + b'\n')
            with self.assertRaisesRegex(RuntimeError, 'inventory changed'):
                _run(interrupted)
            self.assertEqual(rollback_control.request(control), pending)
            bundle_manifest.write_bytes(frozen)
            _resume_queued_rollback(interrupted)
            _verify_recovered_model_checkpoint(interrupted)
            self.assertIsNone(rollback_control.request(control))
            self.assertEqual(fit.read_bytes(), checked)
            self.assertEqual(json.loads(predict.read_bytes())['state'], 'verified')
            captures = []
            for base in (clean, interrupted):
                with _environment(base):
                    trusted = DB.load('trade', 'day', _DAYS[0], vb_level='never')
                    self.assertTrue(trusted['close'].eq(10.).all())
                    fallback = rollback_sources.TSBackUpDataTransform()
                    self.assertTrue(fallback.path_record(_DAYS[0]).is_file())
                    self.assertFalse(fallback.path_record(_DAYS[1]).exists())
                    index_source, index_key = _INDEX.split('/')
                    index = DB.load(index_source, index_key, vb_level='never').sort_values('trade_date')
                    self.assertEqual(index['close'].tolist(), [15., 19., 20., 18.])
                    citic = DB.load('index_daily', _ZX_CODE, vb_level='never')
                    self.assertEqual(citic['close'].tolist(), [15., 21., 28., 18.])
                    retired = DB.load('index_daily', _RETIRED_ZX_CODE, vb_level='never')
                    self.assertEqual(retired['trade_date'].tolist(), [_DAYS[0]])
                    balance = DB.load('financial', 'balance', _STATEMENT_DATE, vb_level='never')
                    self.assertEqual(balance['total_assets'].tolist(), [100., 220.])
                    analysts = DB.load('analyst', 'report', _REPORT_DATE, vb_level='never')
                    self.assertEqual(analysts['report_date'].tolist(), [_REPORT_DATE])
                    risk = DB.load('exposure', 'daily_risk', _DAYS[1], vb_level='never')
                    np.testing.assert_allclose(risk['true_range'], [.2, .2])
                    market_risk = DB.load('market_daily', 'risk', vb_level='never')
                    np.testing.assert_allclose(market_risk['market_day_true_range'], [.2, .6])
                    source, key = _ZX.split('/')
                    self.assertEqual(DB.load(source, key, _DAYS[1], vb_level='never')['close'].tolist(), [21.])
                    current, _ = annual._current(annual._root())
                    market = pd.read_feather(current / '2026-market.feather')
                    np.testing.assert_allclose(market['return_close'].iloc[:4], [.2, .2, 1 / 3, 1 / 3])
                    membership = pd.read_feather(current / '2026-membership.feather')
                    self.assertEqual(sorted(membership['date'].unique()), list(_DAYS))
                    captures.extend([market, membership])
                    exports = [(base / location / 'factor.csv').read_bytes() for location in ('data', 'mirror')]
                    self.assertEqual(exports, [b'factor_name,last_value\nfixture_close,12.0\n'] * 2)
                    self.assertFalse(DataBlock.path_raw('trade', 'day', dump_suffix='.feather').exists())
                    for mode in _MODES:
                        path = PATH.datablock / mode / 'Y.mmap'
                        block = rollback_preprocess._open_mmap(path)
                        np.testing.assert_allclose(block.values.numpy()[0, :, 0, 0], [10., 12., 16.])
                        self.assertIsNotNone(read_window(path))
            for actual, expected in zip(captures[:2], captures[2:], strict=True):
                pd.testing.assert_frame_equal(actual, expected)

    def test_superseded_cutoff_releases_unwritten_request(self) -> None:
        with TemporaryDirectory() as storage:
            base = Path(storage).resolve() / 'case'
            _setup(base)

            def publish_next_day(*args, **kwargs) -> None:
                DB.save(_quotes(17.), 'trade', 'day', 20261216, vb_level='never')

            with (_environment(base),
                  patch('src.automation.scheduling.install_flow.check_business_tasks', side_effect=publish_next_day)):
                with self.assertRaisesRegex(ValueError, 'cutoff precedes'):
                    UpdateAPI.rollback(_DAYS[0], source_bundle=str(base / 'bundle'))
                self.assertIsNone(rollback_control.request(base / 'control'))
                self.assertFalse((base / 'control' / 'rollback-journal').exists())
                raw = DB.load('trade', 'day', _DAYS[1], vb_level='never')
                self.assertTrue(raw['close'].eq(11.).all())

    def test_streamlit_runner_passes_rollback_args_to_the_admitted_endpoint(self) -> None:
        entry = runpy.run_path(str(PATH.scpt / '.core' / '0.run_api_endpoint.py'))['main']
        tool = entry.__globals__['ScriptTool']
        class Recorder:
            kwargs: dict = {}

            def __call__(self, func):
                return func

        with (patch('src.api.pkgs.update.rollback_update') as endpoint,
              patch('src.automation.scheduling.maintenance_gate.script_permit', side_effect=AssertionError),
              patch.object(tool, 'backend_recorder', new=lambda self, func: func),
              patch.object(tool, 'autorun_task', new=Recorder()),
              patch.object(tool, 'script_lock', new=lambda self, func: func)):
            entry(qualname='src.api.pkgs.update.UpdateAPI.rollback', rollback_date=_DAYS[0],
                  source_bundle='/fixture/input')
        endpoint.assert_called_once_with(_DAYS[0], source_bundle='/fixture/input')

    def test_registry_covers_index_and_keeps_rolling_benchmark_partition(self) -> None:
        tables = rollback_sources._tables()
        self.assertNotIn('index_daily/ignore', tables)
        self.assertGreaterEqual(sum(name.startswith('index_daily/') for name in tables), 10)
        self.assertIsNone(tables['benchmark/csi300'].observation)
        self.assertEqual(tables['benchmark/csi300'].partition, 'rolling')
        self.assertIn('trade/min', tables)
        self.assertEqual(tables['financial/cashflow'].observation, 'f_ann_date')
