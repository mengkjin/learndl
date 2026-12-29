"""Mixed worklist entries share validated options across dispatch and execution."""
from __future__ import annotations

from contextlib import closing, contextmanager, nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import tempfile

import yaml

from src.proj import Logger, PATH, Proj
from src.res.model.workflow.execution import ScheduleWorklist
from src.ops import maintenance_work as maintenance
from src.ops.scheduling.data_maintenance import TASK
from src.res.model.workflow.worklist_state import AutomaticDeferred, WorklistState
from src.res.model.workflow.worklists import load
from src.ops.scheduling import idle_worklist as idle
from src.res.model.config.config import ScheduleConfig

__all__ = []


class WorklistOptionsTest(TestCase):
    def test_mixed_entries_inherit_and_override(self):
        entries = WorklistState.entries({
            'resume': True, 'mode': 'quick', 'lifecycle': {'step': 2, 'window': 1000}, 'stage': 0,
            'fit': ['one', {'name': 'two', 'resume': False, 'mode': 'sparse',
                            'lifecycle': {'step': 3}, 'start': 20200102, 'stage': 1}],
        })
        self.assertEqual(list(entries), ['one', 'two'])
        self.assertEqual(entries['one']['lifecycle'], {'mode': 'quick', 'step': 2, 'window': 1000})
        self.assertTrue(entries['one']['resume'])
        self.assertFalse(entries['two']['resume'])
        self.assertEqual([entries[name]['stage'] for name in entries], [0, 1])
        self.assertEqual(entries['two']['lifecycle'], {'mode': 'sparse', 'step': 3, 'window': 1000})

    def test_strings_keep_existing_defaults(self):
        self.assertEqual(WorklistState.entries({'fit': ['a', 'a']}), {'a': {'resume': False, 'force': False}})
        self.assertEqual(WorklistState.options({'fit': [], 'resume': True}, 'standalone'),
                         {'resume': True, 'force': False})

    def test_daily_comparisons_only_defer_the_persisted_alpha158_input(self):
        from src.res.model.config.config import ModelConfig

        worklist, _, errors = load()
        self.assertEqual(errors, [])
        for folder, filename, prefix, variants in [
                ('stock_jepa', 'jepa.yaml', 'stock_jepa_',
                 ['direct', 'supervised', 'anchor', 'no_revision', 'dual', 'full', 'full_no_revision']),
                ('master', 'master_day.yaml', 'master_day_',
                 ['latent', 'local', 'ungated', 'multiscale', 'dense', 'alpha158', 'alpha360'])]:
            items = {name: source for name, source in worklist['_sources'].items()
                     if Path(source['path']).name == filename}
            self.assertEqual(list(items), [prefix + variant for variant in variants])
            for name, source in items.items():
                with self.subTest(name=name):
                    opts = source['options']
                    self.assertEqual(source['reference'], f'{folder}/{name}')
                    self.assertEqual(opts['lifecycle'], {'mode': 'sparse', 'step': 2})
                    self.assertEqual((opts['stage'], opts['resume'], opts['force'], opts['short_test']),
                                     (0, False, False, False))
                    cfg = ModelConfig(schedule_name=source['reference'], stage=opts['stage'], selection=0,
                                      resume=0, lifecycle_options=opts['lifecycle'], short_test=False, vb_level='never')
                    self.assertEqual('alpha158' in cfg.seq_lens, name == 'master_day_alpha158')
                    expected = 'alpha158_backfill' if 'alpha158' in cfg.seq_lens else None
                    self.assertEqual(opts.get('after_maintenance'), expected)
                    self.assertNotIn('after', opts)

    def test_master_round1_obeys_version_gate(self):
        with patch('src.res.model.workflow.worklists.git_time', return_value=1):
            worklist, _, errors = load(automatic=True)
        self.assertEqual(errors, [])
        items = {name: source for name, source in worklist['_sources'].items()
                 if Path(source['path']).name == 'master_day_round1.yaml'}
        self.assertEqual(list(items), ['master_day_' + variant for variant in (
            'ms_ungated', 'ms_polar', 'ms_top', 'ms_softtop', 'ms_capped', 'ms_long', 'ms_recent', 'alpha360_ungated',
        )])
        for name, source in items.items():
            with self.subTest(name=name):
                opts = source['options']
                self.assertEqual(source['reference'], f'master/{name}')
                self.assertEqual(opts['lifecycle'], {'mode': 'sparse', 'step': 2})
                self.assertEqual((opts['stage'], opts['resume'], opts['force'], opts['short_test']),
                                 (0, False, False, False))
                with patch.object(Proj, 'version', '0.7.33'):
                    self.assertEqual(WorklistState.wait_reason(worklist, name, opts),
                                     'Waiting for code version >= 0.8.0 (current 0.7.33)')
                with patch.object(Proj, 'version', '0.8.0'):
                    self.assertIsNone(WorklistState.wait_reason(worklist, name, opts))

    def test_jepa_rank_runs_a_full_matched_pair_after_080(self):
        from src.res.model.config.config import ModelConfig

        with patch('src.res.model.workflow.worklists.git_time', return_value=1):
            worklist, _, errors = load(automatic=True)
        self.assertEqual(errors, [])
        items = {name: source for name, source in worklist['_sources'].items()
                 if Path(source['path']).name == 'jepa_rank.yaml'}
        self.assertEqual(list(items), ['stock_jepa_rank', 'stock_jepa_rank_no_jepa'])
        configs = []
        for name, source in items.items():
            opts = source['options']
            self.assertEqual(source['reference'], f'stock_jepa/{name}')
            self.assertEqual(opts['lifecycle'], {'mode': 'full'})
            self.assertEqual((opts['stage'], opts['resume'], opts['force'], opts['short_test']),
                             (0, False, False, False))
            self.assertEqual((opts['start'], opts['end']), (20170103, 20261216))
            with patch.object(Proj, 'version', '0.7.33'):
                self.assertEqual(WorklistState.wait_reason(worklist, name, opts),
                                 'Waiting for code version >= 0.8.0 (current 0.7.33)')
            with patch.object(Proj, 'version', '0.8.0'):
                self.assertIsNone(WorklistState.wait_reason(worklist, name, opts))
            configs.append(ModelConfig(schedule_name=source['reference'], stage=0, selection=0, resume=0,
                                       start=opts['start'], end=opts['end'], lifecycle_options=opts['lifecycle'],
                                       short_test=False, vb_level='never'))
        active, control = configs
        self.assertEqual(active.model_module, control.model_module)
        self.assertEqual((active.window, control.window), (2400, 2400))
        self.assertEqual((active.max_epoch, control.max_epoch), (40, 40))
        self.assertEqual((active.random_seed, control.random_seed), (42, 42))
        self.assertTrue(active.special['paired_fit_seed'] and control.special['paired_fit_seed'])
        self.assertEqual((active.beg_date, active.end_date), (control.beg_date, control.end_date))
        self.assertNotEqual(active.base_path.base, control.base_path.base)
        for cfg in configs:
            cfg.parser_stage(cfg.options.stage)
            self.assertEqual(cfg.queue_of_stages, ['data', 'fit', 'test'])
            self.assertEqual(cfg.lifecycle_options, {'mode': 'full'})
        self.assertEqual(active.criterion_loss, control.criterion_loss)
        active_params, = active.model_param
        control_params, = control.model_param
        self.assertEqual(active_params['jepa_weight'], 0.1)
        self.assertEqual(control_params, active_params | {'jepa_weight': 0.0})
        active_path = ScheduleConfig.find_path(name=items['stock_jepa_rank']['reference'])
        control_path = ScheduleConfig.find_path(name=items['stock_jepa_rank_no_jepa']['reference'])
        assert active_path is not None and control_path is not None
        active_schedule = yaml.safe_load(active_path.read_text())
        control_schedule = yaml.safe_load(control_path.read_text())
        self.assertEqual(control_schedule.pop('algo'), {'stock_jepa_rank': {'jepa_weight': 0.0}})
        self.assertEqual(control_schedule, active_schedule)

    def test_invalid_entries_rejected(self):
        for entry in ({'name': 'a', 'resume': 'false'}, {'name': 'a', 'mode': 'quik'},
                      {'name': 'a', 'after_maintenance': True}, {'name': 'a', 'after_maintenance': 'bad/id'},
                      {'name': 'a', 'resuem': True}, {'name': 'a', 'lifecycle': {'step': 0}},
                      {'name': 'a', 'lifecycle': {'step': True}}, {'name': 'a', 'lifecycle': {'stage': 'production'}},
                      {'name': 'a', 'start': 20260230}, {'name': 'a', 'start': 20260101, 'end': 20250101},
                      {'name': 'a', 'stage': True}, {'name': 'a', 'stage': '1'}, {'name': 'a', 'stage': 3},
                      {'name': 'a', 'mode': 'quick', 'lifecycle': {'mode': 'sparse'}}, {'resume': True}):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                WorklistState.entries({'fit': [entry]})
        with self.assertRaisesRegex(ValueError, 'Conflicting worklist entries'):
            WorklistState.entries({'fit': ['a', {'name': 'a', 'mode': 'sparse'}]})


class WorklistExecutionTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.worklist = self.root / 'worklists' / 'main.yaml'
        self.worklist.parent.mkdir()
        self.schedule = self.root / 'schedule.yaml'
        self.schedule.write_text('model.module: gru\n')
        self.enterContext(patch.object(PATH, 'lc_machine', self.root))
        self.enterContext(patch.object(PATH, 'sched_worklists', self.worklist.parent))
        self.enterContext(patch('src.res.model.workflow.worklists.git_time', return_value=1))
        self.enterContext(patch('src.res.model.lifecycle.training_history.git', return_value=None))
        self.enterContext(patch.object(ScheduleConfig, 'find_path', return_value=self.schedule))
        self.enterContext(patch.object(ScheduleConfig, 'check_name_exist', return_value=True))
        self.enterContext(patch('src.res.model.workflow.execution.MACHINE', SimpleNamespace(platform_server=True)))
        self.enterContext(patch('src.res.model.workflow.execution.as_script_main', side_effect=lambda *_: nullcontext()))
        self.enterContext(patch.object(ScheduleWorklist, '_release_gpu_memory'))
        self.enterContext(patch('src.res.model.lifecycle.training_history.collect_training_runs', self.collect))
        self.main = Mock(side_effect=self.train)
        self.enterContext(patch.object(ScheduleWorklist, '_load_schedule_main', return_value=self.main))
        self.runs = []
        self.config = {'resume': True, 'fit': ['one', {'name': 'two', 'resume': False, 'mode': 'sparse', 'stage': 2,
                                                      'lifecycle': {'step': 3}}]}
        self.write()

    def write(self):
        self.worklist.write_text(yaml.safe_dump(self.config))

    @contextmanager
    def collect(self, **kwargs):
        self.runs = []
        yield self.runs

    def train(self, **kwargs):
        self.runs.append({'run_id': kwargs['schedule_name'], 'status': 'success', 'model_path': str(self.root / 'model')})
        return SimpleNamespace(success=True, execution_success=True)

    def test_manual_worklist_forwards_each_entry(self):
        ScheduleWorklist().run()
        first, second = self.main.call_args_list
        self.assertTrue(first.kwargs['resume'])
        self.assertNotIn('stage', first.kwargs)
        self.assertNotIn('lifecycle_options', first.kwargs)
        self.assertFalse(second.kwargs['resume'])
        self.assertEqual(second.kwargs['stage'], 2)
        self.assertEqual(second.kwargs['lifecycle_options'], {'mode': 'sparse', 'step': 3})
        state = WorklistState('two').read()
        assert state is not None
        self.assertEqual(state['options']['lifecycle'], {'mode': 'sparse', 'step': 3})
        ScheduleWorklist().run()
        self.assertEqual(self.main.call_count, 2)

    def test_dependent_run_waits_for_success_at_current_revision(self):
        self.config['fit'][1]['after'] = 'one'
        self.write()
        with self.assertRaisesRegex(AutomaticDeferred, 'Waiting for successful worklist entry'):
            ScheduleWorklist(automatic=True, only_schedule='two').run()
        self.main.assert_not_called()
        ScheduleWorklist().run()
        self.assertEqual([call.kwargs['schedule_name'] for call in self.main.call_args_list], ['one', 'two'])
        self.config['rerun_mark'] = 'revised'
        self.write()
        with self.assertRaisesRegex(AutomaticDeferred, 'Waiting for successful worklist entry'):
            ScheduleWorklist(automatic=True, only_schedule='two').run()
        self.assertEqual(self.main.call_count, 2)

    def test_idle_code_version_gate_is_per_file_and_rechecked_at_launch(self):
        self.config.update(min_code_version='0.7.10', force=True)
        self.write()
        (self.worklist.parent / 'other.yaml').write_text('fit: [three]\n')
        store = Mock()
        store.owned.return_value = []

        with patch.object(Proj, 'version', '0.7.9'):
            request = idle.candidate(store, options={})
            assert request is not None
            self.assertEqual(request['task'], 'three')
            with patch('sys.argv', ['idle', 'worklist-status']), patch.object(Logger, 'stdout') as log:
                idle.main()
            states = json.loads(log.call_args.args[0])['files'][0]['schedules']
            for name in ('one', 'two'):
                self.assertEqual(states[name]['status'], 'waiting')
                self.assertIn('>= 0.7.10 (current 0.7.9)', states[name]['reason'])

        for current in ('0.7.10', '0.8.0'):
            with self.subTest(current=current), patch.object(Proj, 'version', current):
                request = idle.candidate(store, options={})
                assert request is not None
                self.assertEqual(request['task'], 'one')

        with patch.object(Proj, 'version', '0.7.9'):
            with self.assertRaisesRegex(AutomaticDeferred, 'Waiting for code version'):
                ScheduleWorklist(automatic=True, only_schedule='one', expected_version=request['version']).run()
            self.main.assert_not_called()
            self.assertIsNone(WorklistState('one').read())
            ScheduleWorklist(only_schedule='two').run()

        with patch.object(Proj, 'version', '0.7.10'):
            ScheduleWorklist(automatic=True, only_schedule='one', expected_version=request['version']).run()
        self.assertEqual([call.kwargs['schedule_name'] for call in self.main.call_args_list], ['two', 'one'])

    def test_invalid_min_code_version_rejects_only_its_file(self):
        (self.worklist.parent / 'other.yaml').write_text('fit: [three]\n')
        for invalid in (None, True, 0.7, 'v0.7.10', '0.7'):
            with self.subTest(invalid=invalid):
                self.config['min_code_version'] = invalid
                self.write()
                worklist, _, errors = load(automatic=True)
                self.assertEqual(list(WorklistState.entries(worklist)), ['three'])
                self.assertEqual(len(errors), 1)
                self.assertIn('min_code_version', errors[0])

    def test_maintenance_gate_skips_without_an_attempt_then_releases_once(self):
        self.enterContext(patch.object(maintenance, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(maintenance, 'report'))
        self.config['fit'] = [{'name': 'one', 'after_maintenance': 'alpha158_backfill'}, 'two']
        self.write()
        store = Mock()
        store.owned.return_value = []
        self.assertEqual((idle.candidate(store, options={}) or {})['task'], 'two')
        self.assertFalse((self.root / 'data-maintenance').exists())
        with patch('sys.argv', ['idle', 'worklist-status']), patch.object(Logger, 'stdout') as log:
            idle.main()
            status = json.loads(log.call_args.args[0])['files'][0]['schedules']['one']
            self.assertEqual(status['status'], 'waiting')
            self.assertIn('alpha158_backfill', status['reason'])
        ScheduleWorklist().run()
        self.assertEqual([call.kwargs['schedule_name'] for call in self.main.call_args_list], ['two'])
        self.assertIsNone(WorklistState('one').read())

        maintenance.reconcile_continuous('original')
        task = next(job for job in maintenance._continuous() if job.identity == 'alpha158_backfill')
        with closing(maintenance._db()) as db, db:
            db.executemany('INSERT INTO work VALUES (?,?,?,?,?)',
                           [(TASK, f'{task.identity}/old', 'complete', '', 0),
                            ('nightly_maintenance', task.key, 'complete', '', 0)])
        self.assertIsNone(idle.candidate(store, options={}))
        for state in ['waiting on data', 'error', 'pending', 'complete']:
            with closing(maintenance._db()) as db, db:
                db.execute('INSERT OR REPLACE INTO work VALUES (?,?,?,?,?)', (TASK, task.key, state, '', 0))
            if state != 'complete':
                self.assertIsNone(idle.candidate(store, options={}))
        request = idle.candidate(store, options={})
        assert request is not None
        self.assertEqual(request['task'], 'one')
        # A stage change between dispatch and launch invalidates the old receipt.
        config = maintenance._declarations()
        declaration = next(row for row in config['tasks'] if row['id'] == task.identity)
        declaration['stages']['values']['revision'] = 'v2'
        with patch.object(maintenance, '_declarations', return_value=config):
            with self.assertRaisesRegex(AutomaticDeferred, 'changed maintenance plan'):
                ScheduleWorklist(automatic=True, only_schedule='one', expected_version=request['version']).run()
            self.assertIsNone(WorklistState('one').read())
            maintenance.reconcile_continuous('new')
            self.assertIsNone(idle.candidate(store, options={}))
            updated = next(job for job in maintenance._continuous() if job.identity == task.identity)
            maintenance.run_work(TASK, [updated], lambda _: ('complete', 'verified'), lambda: None)
            self.assertEqual(idle.candidate(store, options={}), request)
            ScheduleWorklist(automatic=True, only_schedule='one', expected_version=request['version']).run()
            self.assertIsNone(idle.candidate(store, options={}))
        self.assertEqual([call.kwargs['schedule_name'] for call in self.main.call_args_list], ['two', 'one'])
        store.put.assert_not_called()

    def test_maintenance_gate_preserves_an_admitted_fit_but_checks_remaining_work(self):
        self.enterContext(patch.object(maintenance, 'runtime_dir', return_value=self.root))
        self.config['fit'] = [{'name': name, 'after_maintenance': 'alpha158_backfill'} for name in ('one', 'two')]
        self.write()
        revisions = WorklistState.revisions('one')
        WorklistState('one').save(status='paused', revisions=revisions, maintenance_resume_id='paused')
        ticket = {'id': 'paused', 'worklist': {'name': 'one', 'remaining': ['two'], 'revisions': revisions}}
        ScheduleWorklist(automatic=True, maintenance_ticket=ticket).run()
        self.main.assert_called_once()
        self.assertTrue(self.main.call_args.kwargs['resume'])
        self.assertEqual(self.main.call_args.kwargs['schedule_name'], 'one')
        self.assertIsNone(WorklistState('two').read())

    def test_deferred_cuda_fit_keeps_worklist_retryable(self):
        from src.proj.util.script.result import ScriptResult
        self.main.side_effect = None
        self.main.return_value = SimpleNamespace(result=ScriptResult.deferred('CUDA unavailable'))
        with self.assertRaisesRegex(AutomaticDeferred, 'CUDA unavailable'):
            ScheduleWorklist(automatic=True, only_schedule='one').run()
        state = WorklistState('one').read()
        assert state is not None
        self.assertEqual(state['status'], 'deferred')
        self.assertIsNone(WorklistState('two').read())

    def test_dispatch_and_automatic_execution_use_same_item(self):
        store = Mock()
        store.owned.return_value = []
        WorklistState('one').save(status='success', revisions=WorklistState.revisions('one'))
        worklist, schedules, missing = idle.worklist_schedules(store)
        self.assertEqual(missing, [])
        with patch.object(WorklistState, 'decision', wraps=WorklistState.decision) as decide:
            request = idle._candidate(store, worklist, schedules, options={})
        assert request is not None
        self.assertEqual(request['task'], 'two')
        self.assertFalse(decide.call_args.kwargs['resume'])
        ScheduleWorklist(automatic=True, only_schedule='two', expected_version=request['version']).run()
        self.assertEqual(self.main.call_args.kwargs['lifecycle_options'], {'mode': 'sparse', 'step': 3})
        self.assertEqual(self.main.call_args.kwargs['stage'], 2)
        self.assertFalse(self.main.call_args.kwargs['resume'])
        self.assertEqual(self.main.call_args.kwargs['resume_selection'], 'latest')
        self.config['fit'][1]['mode'] = 'quick'
        self.write()
        with self.assertRaises(AutomaticDeferred):
            ScheduleWorklist(automatic=True, only_schedule='two', expected_version=request['version']).run()
        self.assertEqual(self.main.call_count, 1)

    def test_dictionary_membership_allows_explicit_request(self):
        WorklistState('two').request_training('request-1')
        self.assertTrue(WorklistState('two').request_path.is_file())

    def test_retired_factorseq_pause_does_not_drop_current_batch_entries(self):
        name = 'factorseq_v3_temporal'
        ticket = dict(id='paused', schedule_name=name,
                      worklist=dict(name=name, automatic_source=False, remaining=['two'],
                                    revisions={'schedule': {'sha256': 'stale'}}))
        ScheduleWorklist(automatic=True, maintenance_ticket=ticket).run()
        self.main.assert_called_once()
        self.assertEqual(self.main.call_args.kwargs['schedule_name'], 'two')
        self.assertFalse(self.main.call_args.kwargs['resume'])

    def test_manual_batch_continues_active_item_then_remaining_items(self):
        from src.ops.scheduling import training_maintenance as maintenance

        self.enterContext(patch('src.res.model.workflow.worklists.git_time', return_value=None))
        def pause_first(**kwargs):
            paused = maintenance._worklist.get()
            raise maintenance.TrainingPaused({
                'id': 'test-run', 'maintenance': {'kind': 'git'}, 'worklist': paused,
            })

        self.main.side_effect = pause_first
        with patch.object(maintenance, 'enqueue') as enqueue:
            paused = ScheduleWorklist().run()
        enqueue.assert_called_once_with(paused)
        self.assertEqual(self.main.call_count, 1)
        self.assertEqual((WorklistState('one').read() or {}).get('status'), 'paused')
        self.assertEqual(paused.ticket['worklist']['remaining'], ['two'])
        self.assertFalse(paused.ticket['worklist']['automatic_source'])

        self.main.side_effect = self.train
        (self.worklist.parent / 'extra.yaml').write_text('fit: [three]\n')
        ScheduleWorklist(automatic=True).run()
        self.assertEqual(self.main.call_count, 1)
        ScheduleWorklist(automatic=True, maintenance_ticket=paused.ticket).run()
        self.assertEqual([call.kwargs['schedule_name'] for call in self.main.call_args_list], ['one', 'one', 'two'])
        self.assertTrue(self.main.call_args_list[1].kwargs['resume'])
        self.assertEqual(self.main.call_args_list[1].kwargs['resume_selection'], 'latest')
        for name in ('one', 'two'):
            self.assertEqual((WorklistState(name).read() or {}).get('status'), 'success')

    def test_legacy_manual_batch_keeps_order_and_skips_completed_items(self):
        extra = self.worklist.parent / 'remaining.yaml'
        extra.write_text('fit: [three, four, new]\n')
        self.enterContext(patch('src.res.model.workflow.worklists.git_time',
                                side_effect=lambda path: None if path == extra else 1))
        with patch('src.res.model.lifecycle.training_history.git', return_value='tracked'):
            revisions = WorklistState.revisions('one')
            WorklistState('one').save(status='paused', revisions=revisions, maintenance_resume_id='pause')
            WorklistState('two').save(status='success', revisions=WorklistState.revisions('two'))
            ticket = {'id': 'pause', 'managed_parent': 'previous-worker',
                      'worklist': {'name': 'one', 'remaining': ['four', 'two', 'three'], 'revisions': revisions}}
            ScheduleWorklist(automatic=True, maintenance_ticket=ticket).run()
        self.assertEqual([call.kwargs['schedule_name'] for call in self.main.call_args_list], ['one', 'four', 'three'])

    def test_superseded_paused_request_does_not_open_old_model(self):
        ticket = {'id': 'test-run', 'worklist': {'name': 'one', 'remaining': [], 'revisions': WorklistState.revisions('one')}}
        self.config['fit'] = [{'name': 'one', 'resume': False}]
        self.write()
        with self.assertRaisesRegex(AutomaticDeferred, 'superseded'):
            ScheduleWorklist(automatic=True, maintenance_ticket=ticket).run()
        self.main.assert_not_called()
