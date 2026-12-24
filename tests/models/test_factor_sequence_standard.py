"""Standard FactorSeq daily inputs, incremental alignment and unqueued rolling schedules."""
from __future__ import annotations

__all__ = []

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml

from src.data import DATAVENDOR
from src.data.preprocess import PrePros
from src.data.preprocess.factor_sequence import daily
from src.data.preprocess.factor_sequence.schema import FACTORS, KEYS
from src.data.util import DataBlock
from src.ops.maintenance_jobs import factor_sequence as maintenance
from src.ops.maintenance_work import _continuous
from src.ops.nightly_factor_repair import Repair
from src.proj import Base, CALENDAR, DB, PATH, Save
from src.res.algo.api import AlgoModule
from src.res.model.runtime.config.config import ModelConfig
from src.res.model.runtime.data.data_module import DataModule
from src.res.model.runtime.data.module_data import ModuleData
from src.res.model.workflow.worklist_state import WorklistState


class StandardInputs(unittest.TestCase):
    def test_sources(self):
        frame = pd.DataFrame({'secid': [1, 2], 'etop_est': [1., np.nan]})
        with patch.object(DB, 'load', return_value=frame):
            self.assertTrue(pd.isna(daily.read_partition('etop_est', 20110104).loc[2, 'etop_est']))
            with self.assertRaises(ValueError):
                daily.read_partition('dtop', 20110104)
        with patch.object(DB, 'load', return_value=pd.DataFrame()):
            with self.assertRaises(FileNotFoundError):
                daily.read_partition('dtop', 20110104)
        self.assertEqual(daily.source('risk_beta'), ('models', 'tushare_cne5_exp'))
        for key in KEYS[:2]:
            processor = PrePros.get_processor(key, 'fit', vb_level='never')
            with patch.object(processor, 'dump_exists', return_value=False), patch.object(processor, 'pre_process') as build:
                self.assertEqual(processor._build_locked(False, False, None), Base.UpdateFlag.SKIPPED)
                build.assert_not_called()

    def test_causal_stock_and_shared_performance_at_shard_boundary(self):
        days = np.array([20110104, 20110105, 20110106, 20110107, 20110110])
        ids = np.arange(60)
        desc = pd.DataFrame({'list_dt': 20100101, 'delist_dt': 99991231}, index=ids)
        desc.loc[0, 'list_dt'] = days[2]
        desc.loc[1, 'delist_dt'] = days[2]
        price = pd.DataFrame(100. + np.arange(5)[:, None]*ids[None, :], index=days, columns=ids)

        def partition(name, day):
            values = np.where(day == days[-1], -ids, ids).astype(float)
            if name == 'etop_est':
                values[5] = np.nan
                if day in days[1:3]:
                    values[6] = np.nan
            if name == 'risk_lncap':
                return pd.DataFrame({'size': values, 'beta': values}, index=ids)
            return pd.DataFrame({name: values}, index=ids)

        with (TemporaryDirectory() as root,
              patch.object(daily, '_universe', return_value=desc),
              patch.object(CALENDAR, 'range', side_effect=lambda start, end, *args: days[days <= end]),
              patch.object(daily, 'read_partition', side_effect=partition),
              patch.object(DATAVENDOR.TRADE, 'get_specific_data', return_value=price)):
            full = daily.stocks(int(days[0]), int(days[-1]), [])
            first = daily.stocks(int(days[0]), int(days[1]), [])
            path = Path(root) / 'seed.mmap'
            Save.mmap(first.values, path, index={'date': first.date, 'secid': first.secid, 'feature': first.feature})
            second = daily.stocks(int(days[2]), int(days[-1]), [path])
            torch.testing.assert_close(full.values, torch.cat([first.values, second.values], 1))
            self.assertEqual(list(full.feature), daily.features('factorseq'))
            f = FACTORS.index('etop_est')
            self.assertTrue(full.values[5, :, 0, 99+f].eq(1).all())
            self.assertEqual(full.values[6, 1, 0, 33+f], 0)
            self.assertAlmostEqual(float(full.values[6, 3, 0, 66+f]), np.log1p(3)/np.log1p(252))
            self.assertEqual(full.values[0, 1, 0, 33], 0)
            self.assertEqual(full.values[0, 2, 0, 33], 1)
            self.assertEqual(full.values[1, 2, 0, 33], 0)
            shared = daily.performance(int(days[0]), int(days[-1]))
            tail = daily.performance(int(days[2]), int(days[-1]))
            torch.testing.assert_close(shared.values[:, 2:], tail.values)
            self.assertEqual(list(shared.feature), daily.features('factorperf'))
            self.assertEqual(tuple(shared.shape), (1, 5, 1, 132))
            self.assertTrue(shared.values[0, 0].eq(0).all())
            self.assertEqual(shared.values[0, -1, 0, 0], -1.)
            self.assertEqual(shared.values[0, -1, 0, 1], 1.)
            self.assertLess(shared.values[0, -1, 0, 2], 0.)

    def test_resume_rechecks_revised_sessions_and_carries_stock_state_only(self):
        stamps = {20110104: [10], 20110105: [11], 20110106: [12]}
        listings = pd.DataFrame({'list_dt': [20110101], 'delist_dt': [99991231]}, index=[1])
        with (closing(sqlite3.connect(':memory:')) as db,
              patch.object(daily, '_universe', return_value=listings),
              patch.object(CALENDAR, 'range', return_value=list(stamps)),
              patch.object(daily, 'partition_stamps', side_effect=stamps.__getitem__),
              patch.object(daily, 'read_partition') as read,
              patch.object(maintenance.FactorCalculator, 'get') as calc):
            ledger = Repair(db, lambda: None, 0)
            maintenance._sources(ledger, 20110106)
            self.assertEqual(read.call_count, 3 * 32)
            read.reset_mock()
            maintenance._sources(ledger, 20110106)
            read.assert_not_called()
            first = daily.shard_version('factorseq', [20110104], '')
            second = daily.shard_version('factorseq', [20110105], first)
            listings.loc[1, 'delist_dt'] = 20110104
            self.assertNotEqual(first, daily.shard_version('factorseq', [20110104], ''))
            listings.loc[1, 'delist_dt'] = 99991231
            stamps[20110106] = [13]
            self.assertEqual(second, daily.shard_version('factorseq', [20110105], first))
            stamps[20110104] = [15]
            changed = daily.shard_version('factorseq', [20110104], '')
            self.assertNotEqual(second, daily.shard_version('factorseq', [20110105], changed))
            maintenance._sources(ledger, 20110106)
            self.assertEqual(read.call_count, 2 * 32)
            calc.assert_not_called()
            stamps[20110105] = [14]
            read.side_effect = FileNotFoundError('exposure')
            with self.assertRaisesRegex(FileNotFoundError, 'CNE5'):
                maintenance._sources(ledger, 20110106)
            calc.assert_not_called()

    def test_alignment_keeps_shared_rows_and_unknown_listing(self):
        data = ModuleData.initialize(list(KEYS), y_labels=['std_lag1_10'], vb_level='never')
        self.assertEqual(data.data_type_list, list(KEYS))
        self.assertFalse(data.config.fit_for_cache)
        days = np.array([20110104, 20110105])
        for key in (*KEYS, 'y'):
            names = daily.features(key) if key != 'y' else ['std_lag1_10']
            ids = np.arange(2 if key == 'y' else 1)
            data.blocks[key] = DataBlock(torch.zeros(len(ids), 2, 1, len(names)), date=days,
                                         secid=ids, feature=np.asarray(names))
        with patch.object(data, 'target_start_end', return_value=(20110104, 20110105)):
            data._align_blocks()
        self.assertTrue(data.blocks['factorseq'].values[1, :, :, 99:].eq(1).all())
        self.assertEqual(data.blocks['factorperf'].shape[0], 1)
        self.assertEqual(data.blocks['factormarket'].shape[0], 1)


class StandardSchedules(unittest.TestCase):
    def test_slowest_required_stream_limits_updates(self):
        ends = dict(factorseq=20261218, factorperf=20261218, factormarket=20261217)
        with patch.object(DataBlock, 'max_data_date', side_effect=lambda key, frame: ends[key]):
            self.assertEqual(ModuleData.max_data_date(list(KEYS)), 20261217)
            self.assertEqual(ModuleData.max_data_date(list(KEYS[:2])), 20261218)

    def test_archived_fit_only_resumes_its_own_paused_worklist(self):
        from src.ops.scheduling.training_maintenance import configure_resume
        from src.res.model.runtime import training_history
        from src.res.model.workflow.execution import ScheduleWorklist
        from src.res.model.workflow.worklist_state import AutomaticDeferred
        from unittest.mock import Mock

        name = 'factorseq_v3_temporal'
        with (TemporaryDirectory() as root, patch.object(PATH, 'lc_machine', Path(root)),
              patch.object(PATH, 'sched_worklists', Path(root))):
            state = WorklistState(name)
            archived = training_history.file_revision(PATH.sched_archive / f'{name}.yaml')
            revisions = {'schedule': archived, 'worklist': {'git_commit': 'old'}}
            ticket = dict(id='paused-fit', model_path=root, config_files={}, stage=1, short_test=False,
                          start=20160101, end=20260101, schedule_name=name,
                          worklist=dict(name=name, revisions=revisions, remaining=[], automatic_source=True))
            state.save(status='paused', maintenance_resume_id=ticket['id'], revisions=revisions)
            runner = ScheduleWorklist(automatic=True, maintenance_ticket=ticket)
            self.assertNotIn(name, runner.get_schedules())

            def train(main, **kwargs):
                config = {}
                configure_resume(config, {})
                self.assertEqual(config['base_path'], Path(root))
                self.assertIsNone(config['schedule_name'])
                self.assertTrue(kwargs['resume'])
                runs = training_history._RUNS.get()
                assert runs is not None
                runs.append(dict(run_id='child', status='success', model_path=root))
                return Mock(success=True, execution_success=True, result=None)

            with patch.object(runner, '_train_one_schedule', side_effect=train) as run:
                with self.assertRaises(AutomaticDeferred):
                    ScheduleWorklist(automatic=True, maintenance_ticket=ticket | {'id': 'other'})._run()
                with patch.object(PATH, 'sched_archive', Path(root)), self.assertRaises(AutomaticDeferred):
                    runner._run()
                ticket['schedule_name'] = f'factorseq/{name}'
                runner._run()
                self.assertEqual(run.call_args.kwargs['schedule_name'], ticket['schedule_name'])
                self.assertEqual((state.read() or {})['status'], 'success')
                with self.assertRaises(AutomaticDeferred):
                    runner._run()
                run.assert_called_once()

    def test_dormant_queue(self):
        jobs = {job.identity: job for job in _continuous()}
        self.assertEqual(jobs['factorseq_stock_blocks'].after, ('financial_history_replay',))
        self.assertEqual(set(jobs['factorseq_tracking_ready'].after), {'factorseq_stock_blocks', 'factorseq_market_block'})
        folder = PATH.sched_archive.parent
        template = folder.parent / 'experience/model/factor_sequence/tracking.worklist.yaml'
        entries = WorklistState.entries(yaml.safe_load(template.read_text()))
        self.assertEqual(list(entries), ['factorseq_v4_graph_tracking', 'factorseq_v5_events_tracking'])
        for row in entries.values():
            self.assertFalse(row['resume'])
            self.assertEqual(row['lifecycle'], {'step': 2, 'mode': 'sparse'})
            self.assertIn(row['after_maintenance'], jobs)
        self.assertEqual(entries['factorseq_v5_events_tracking']['after'], 'factorseq_v4_graph_tracking')
        self.assertFalse(template.is_relative_to(PATH.sched_worklists))

    def test_registry_and_rolling_boundaries(self):
        paths = sorted((PATH.sched_archive.parent / 'current/factorseq').glob('*.yaml'))
        self.assertEqual(len(paths), 18)
        for path in paths:
            with self.subTest(name=path.stem):
                config = ModelConfig(schedule_name=path.stem, stage=0, resume=0, short_test=False, vb_level='never')
                self.assertFalse(config.Param.get('input.factor_sequence.dataset'))
                self.assertFalse(config.Param.get('train.factor_sequence.folds'))
                self.assertFalse(config.Param.get('input.factor_sequence.label_snapshot'))
                self.assertEqual(config.Param['callbacks.DetailedAlphaAnalysis']['tasks'], ['factor', 't50'])
                self.assertEqual((config.interval, config.fitting_step, config.max_epoch), (63, 1, 30))
                dims = [len(daily.features(key)) for key in config.input_data_types]
                inputs = [torch.zeros(3 if key == 'factorseq' else 1, config.seq_lens[key], width)
                          for key, width in zip(config.input_data_types, dims)]
                config.update_data_param(dict(zip(config.input_data_types, inputs)))
                net = AlgoModule.get_nn(config.model_module, config.algo_config.params[0])
                with torch.no_grad():
                    scores, _ = net(inputs if len(inputs) > 1 else inputs[0])
                self.assertEqual(tuple(scores.shape), (3, 1))
                self.assertTrue(torch.isfinite(scores).all())
                if path.stem not in ('factorseq_v4_graph_tracking', 'factorseq_v5_events_tracking'):
                    continue
                module = DataModule(config)
                module.setup_new_param('fit', {}, 20260105)
                for available in (1400, 2000):
                    with patch.object(module, 'fit_history_end', return_value=available):
                        module.setup_loader_kwargs()
                    positions = module.step_idx
                    split = module.data_operator.split_sample(torch.ones(1, len(positions), dtype=torch.bool),
                                                              torch.arange(1), positions)
                    train = torch.cat(split['train'])
                    valid = torch.cat(split['valid'])
                    self.assertEqual(len(valid), 252)
                    self.assertEqual(len(train), min(1260, available - 59 - 11 - 252))
                    self.assertLess(train[-1, 1] + 11, valid[0, 1])
                    self.assertEqual(config.skip_horizon + 1, 11)
