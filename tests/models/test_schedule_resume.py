"""Legacy schedule recovery uses archived configuration and an explicit directory."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import torch
import yaml

from src.res.model.training import recording
from src.api.interaction import resume as cli_resume
from src.proj import PATH
from src.res.model.lifecycle import schedule_resume as recovery
from src.res.model.lifecycle import training_history as history
from src.res.model.lifecycle.preparation import start_model
from src.res.model.config.config import ModelConfig
from src.res.model.core.model_path import ModelPath
from src.res.model.training.base_trainer import BaseTrainer

__all__ = []


class LegacyTrainer:
    training_run: history.TrainingRun
    _config: ModelConfig
    _resume_build: dict[str, str] | None = None

    def __init__(self, base_path=None, short_test: bool | None = False):
        self._config_kwargs = {'base_path': base_path, 'schedule_name': 'gru_day_new_rtn'}
        self._kwargs = dict(stage=1, resume=1, selection=0, short_test=short_test, vb_level='never')
        self._resume_selector = cli_resume.select_resume_directory
        self.input_model_kwargs = self._kwargs

    @recording.record_training
    def execute(self):
        BaseTrainer.init_config(cast(BaseTrainer, self))
        self.training_run.configured(self._config)
        return self._config


class LegacyScheduleTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        source = 'model.module: gru\ninput.data.types: day\n'
        for key, relative in [('model', 'models'), ('model_nn', 'models/nn'),
                              ('model_boost', 'models/boost'), ('model_st', 'models/st'),
                              ('lc_machine', 'local'), ('sched', 'schedule')]:
            folder = self.root / relative
            folder.mkdir(parents=True, exist_ok=True)
            self.enterContext(patch.object(PATH, key, folder))
        self.source = PATH.sched / 'gru_day_new_rtn.yaml'
        self.source.write_text(source)
        self.enterContext(patch.object(ModelPath, 'log_operation'))
        self.enterContext(patch.object(history, 'git', return_value=None))
        self.enterContext(patch.object(recording.Save, 'async_wait_all'))
        config = start_model(ModelConfig(schedule_name='gru_day_new_rtn', stage=1, resume=0, selection=0,
                                         short_test=False, vb_level='never'))
        self.original = config.base_path.base
        self.expected_algo = dict(config.algo_config.Param)
        self.expected_model = dict(config.model_config.Param)
        artifact = self.original / 'archive/0/20240101/best/state_dict.pt'
        artifact.parent.mkdir(parents=True)
        torch.save({'weight': torch.ones(1)}, artifact)

    def auto_config(self):
        return recovery.automatic_schedule_config(
            {'schedule_name': 'gru_day_new_rtn', 'base_path': None, 'vb_level': 'never'},
            {'resume': 1, 'stage': 1, 'selection': 0, 'short_test': False,
             'resume_selection': 'latest'})

    def test_pinned_resume_never_selects_a_higher_index_or_a_new_build(self):
        from src.shared.model_provenance import metadata_path, read_properties

        model = ModelPath(self.original)
        props = read_properties(metadata_path(self.original, 'property.jsonl'))['build']
        pin = {'model': model.full_name, 'name': props['name'], 'fingerprint': props['fingerprint']}
        self.copy_run(2)
        trainer = LegacyTrainer()
        trainer._resume_build = pin
        self.assertEqual(trainer.execute().base_path.base, self.original)
        trainer._resume_build = pin | {'fingerprint': 'f' * 32}
        with self.assertRaisesRegex(FileNotFoundError, 'Pinned build'):
            trainer.execute()

    def copy_run(self, index):
        other = self.original.with_name(self.original.name + f'@{index}')
        shutil.copytree(self.original, other)
        return other

    def test_astgnn_legacy_defaults_resume_without_conflating_variants(self):
        for module, key, different in (
            ('astgnn', 'graph_aggregation', 'uniform'),
            ('astgnn_base', 'common_component', 'industry'),
        ):
            with self.subTest(module=module):
                name = 'astgnn_day_z5_no_graph' if module == 'astgnn' else 'astgnn_day_base_a'
                shutil.copyfile(PATH.conf / 'schedule/current/astgnn' / f'{name}.yaml', PATH.sched / f'{name}.yaml')
                cfg = start_model(ModelConfig(schedule_name=name, stage=1, resume=0, selection=0,
                                              short_test=False, vb_level='never'))
                weight = cfg.base_path.base / 'archive/0/20240101/best/state_dict.pt'
                weight.parent.mkdir(parents=True)
                torch.save({'weight': torch.ones(1)}, weight)
                path = cfg.base_path.conf_file(f'algo.{module}')
                params = yaml.safe_load(path.read_text())
                del params[key]
                path.write_text(yaml.safe_dump(params))
                before = path.read_bytes()
                args = {'schedule_name': name, 'base_path': None}
                options = dict(stage=2, resume=1, selection=0, short_test=False, vb_level='never')
                resumed = recovery.automatic_schedule_config(args, options)
                self.assertEqual(resumed.base_path.base, cfg.base_path.base)
                self.assertEqual(resumed.options.resume, 1)
                self.assertEqual(path.read_bytes(), before)
                path.write_text(yaml.safe_dump(params | {key: different}))
                fresh = recovery.automatic_schedule_config(args, options)
                self.assertNotEqual(fresh.base_path.base, cfg.base_path.base)
                self.assertEqual(fresh.options.resume, 0)

    def test_automatic_numeric_order_deleted_and_renamed_runs(self):
        second = self.copy_run(2)
        tenth = self.copy_run(10)
        self.assertEqual(self.auto_config().base_path.base, tenth)
        shutil.rmtree(tenth)
        self.assertEqual(self.auto_config().base_path.base, second)
        renamed = second.with_name(self.original.name + '@7')
        second.rename(renamed)
        self.assertEqual(self.auto_config().base_path.base, renamed)
        shutil.rmtree(renamed)
        chosen = self.auto_config()
        self.assertEqual(chosen.base_path.base, self.original)
        start_model(chosen)
        self.assertTrue(chosen.is_resuming)

    def test_automatic_skips_mismatch_and_corruption(self):
        other = self.copy_run(2)
        file = other / 'configs' / 'algo.gru.yaml'
        algo = yaml.safe_load(file.read_text())
        algo['hidden_dim'] = [999]
        file.write_text(yaml.safe_dump(algo))
        self.assertEqual(self.auto_config().base_path.base, self.original)
        file.write_text('invalid: [')
        self.assertEqual(self.auto_config().base_path.base, self.original)
        shutil.rmtree(self.original)
        chosen = self.auto_config()
        self.assertEqual(chosen.options.resume, 0)
        self.assertFalse(chosen.base_path.base.exists())
        start_model(chosen)
        self.assertNotEqual(chosen.base_path.base, other)
        self.assertEqual(file.read_text(), 'invalid: [')

    def test_automatic_definition_changes_and_runtime_settings(self):
        original = self.source.read_text()
        for change in ('input.sequence.lens: {day: 19}', 'model.window: 19',
                       'train.trainer.learn_rate.base: 0.123',
                       'train.max_epoch: 99'):
            with self.subTest(change=change):
                self.source.write_text(original + change + '\n')
                config = self.auto_config()
                self.assertEqual(config.options.resume, 0)
                self.assertNotEqual(config.base_path.base, self.original)
        self.source.write_text(original + 'callbacks.ActivationCheckpointing: {enabled: true}\n')
        chosen = self.auto_config()
        self.assertEqual(chosen.base_path.base, self.original)
        self.assertTrue(chosen.callback_kwargs['ActivationCheckpointing']['enabled'])

    def test_automatic_trainer_initialization_pins_existing_directory(self):
        self.copy_run(2)
        trainer = LegacyTrainer()
        trainer._kwargs['resume_selection'] = 'latest'
        config = trainer.execute()
        self.assertEqual(config.base_path.model_name_index, 2)
        self.assertTrue(config.is_resuming)

    def test_automatic_rejects_inconsistent_saved_module(self):
        other = self.copy_run(2)
        saved = other / 'configs' / 'model.yaml'
        content = yaml.safe_load(saved.read_text())
        content['model.module'] = 'nn@lstm'
        saved.write_text(yaml.safe_dump(content))
        self.assertEqual(self.auto_config().base_path.base, self.original)

    def test_automatic_missing_saved_artifact_falls_back(self):
        other = self.copy_run(2)
        (other / 'archive/0/20240101/best/state_dict.pt').unlink()
        self.assertEqual(self.auto_config().base_path.base, self.original)

    def test_automatic_rechecks_configuration_before_start(self):
        from src.res.model.lifecycle import resume_validation
        validate = resume_validation.validate_resume
        saved = self.original / 'configs' / 'model.yaml'
        calls = []
        def change_once(config):
            validate(config)
            calls.append(1)
            if len(calls) == 1:
                saved.write_text(saved.read_text() + '\n# changed during validation\n')
        with patch.object(resume_validation, 'validate_resume', side_effect=change_once):
            self.assertEqual(self.auto_config().base_path.base, self.original)
        self.assertEqual(len(calls), 2)

        def change_always(config):
            validate(config)
            saved.write_text(saved.read_text() + '\n# changed again\n')
        with patch.object(resume_validation, 'validate_resume', side_effect=change_always):
            with self.assertRaisesRegex(RuntimeError, 'changed repeatedly'):
                self.auto_config()

    def test_automatic_no_directories_creates_only_after_start(self):
        shutil.rmtree(self.original)
        chosen = self.auto_config()
        self.assertEqual(chosen.options.resume, 0)
        self.assertFalse(chosen.base_path.base.exists())
        start_model(chosen)
        self.assertTrue(chosen.base_path.base.is_dir())
        self.assertFalse(chosen.is_resuming)

    def test_numbered_directory_and_changed_current_module(self):
        target = self.original.with_name(self.original.name + '@3')
        self.original.rename(target)
        self.source.write_text('model:\n  module: lgbm\n')
        with history.collect_training_runs() as runs:
            config = LegacyTrainer().execute()
        self.assertEqual(config.base_path.base, target)
        self.assertEqual(dict(config.algo_config.Param), self.expected_algo)
        self.assertEqual(dict(config.model_config.Param), self.expected_model)
        self.assertEqual(runs[0]['model_path'], str(target))
        self.assertEqual(runs[0]['status'], 'success')
        self.assertIn('lgbm', runs[0]['schedule_source']['content'])

    def test_multiple_candidates_require_explicit_choice(self):
        other = self.original.with_name(self.original.name + '@2')
        shutil.copytree(self.original, other)
        with patch.object(cli_resume.sys.stdin, 'isatty', return_value=True), \
             patch('src.api.cli.AskFor.Options', return_value=SimpleNamespace(valid=True, result=str(other))) as prompt:
            config = LegacyTrainer().execute()
        self.assertEqual(config.base_path.base, other)
        self.assertEqual(set(prompt.call_args.args[0]), {str(self.original), str(other)})
        with patch.object(cli_resume.sys.stdin, 'isatty', return_value=False):
            with self.assertRaisesRegex(ValueError, 'Multiple training directories'):
                LegacyTrainer().execute()

    def test_automatic_latest_uses_numeric_suffix_despite_creation_time(self):
        other = self.original.with_name(self.original.name + '@2')
        shutil.copytree(self.original, other)
        models = [ModelPath(self.original), ModelPath(other)]
        for index, model in enumerate(models):
            os.utime(model.conf_file('model'), (100 + index, 100 + index))
        with patch.object(ModelPath, 'log_file', new_callable=lambda: property(lambda _: SimpleNamespace(read=lambda: []))):
            self.assertEqual(recovery.select_schedule_run('gru_day_new_rtn', short_test=False, policy='latest').base, other)
        from datetime import datetime
        def entries(model):
            timestamp = datetime.fromtimestamp(200 if model.base == self.original else 100)
            return SimpleNamespace(read=lambda: [SimpleNamespace(timestamp=timestamp, title='create_model_path')])
        with patch.object(ModelPath, 'log_file', property(entries)):
            self.assertEqual(recovery.select_schedule_run('gru_day_new_rtn', short_test=False, policy='latest').base, other)

    def test_cancel_does_not_start_or_modify_models(self):
        other = self.original.with_name(self.original.name + '@2')
        shutil.copytree(self.original, other)
        with patch.object(cli_resume.sys.stdin, 'isatty', return_value=True), \
             patch('src.api.cli.AskFor.Options', return_value=SimpleNamespace(valid=False, result=None)), \
             patch('src.res.model.lifecycle.preparation.start_model') as start:
            with self.assertRaises(InterruptedError):
                LegacyTrainer().execute()
            start.assert_not_called()

    def test_recorded_path_is_used_without_selection(self):
        with patch.object(recovery, 'select_schedule_run', side_effect=AssertionError('must not choose')):
            config = LegacyTrainer(ModelPath(self.original), short_test=None).execute()
        self.assertEqual(config.base_path.base, self.original)

    def test_missing_directory_does_not_start_new_training(self):
        shutil.rmtree(self.original)
        with self.assertRaisesRegex(FileNotFoundError, 'no existing training directory'):
            LegacyTrainer().execute()
        self.assertEqual(list(PATH.model_nn.iterdir()), [])

    def test_bad_saved_configs_fail_and_preserve_selected_path(self):
        for name in ('model', 'schedule', 'algo.gru'):
            with self.subTest(name=name):
                file = self.original / 'configs' / f'{name}.yaml'
                content = file.read_bytes()
                file.unlink()
                observed = []
                with history.collect_training_runs(on_update=lambda data: observed.append(dict(data))) as runs:
                    with self.assertRaisesRegex(FileNotFoundError, 'saved configuration is missing'):
                        LegacyTrainer().execute()
                self.assertEqual(runs[0]['model_path'], str(self.original))
                self.assertEqual(runs[0]['status'], 'failed')
                self.assertTrue(any(row['status'] == 'running' and row['model_path'] == str(self.original)
                                    for row in observed))
                file.write_bytes(content)
        (self.original / 'configs/schedule.yaml').write_text('[invalid')
        with self.assertRaisesRegex(ValueError, 'corrupt'):
            LegacyTrainer().execute()

    def test_short_test_candidates_are_separate(self):
        short = PATH.model_st / f'nn@{self.original.name}'
        shutil.copytree(self.original, short)
        self.assertEqual([p.base for p in recovery.find_schedule_runs('gru_day_new_rtn', short_test=False)],
                         [self.original])
        self.assertEqual([p.base for p in recovery.find_schedule_runs('gru_day_new_rtn', short_test=True)], [short])
        self.source.write_text('model:\n  module: lgbm\n')
        saved_file = short / 'configs/model.yaml'
        saved = yaml.safe_load(saved_file.read_text())
        saved['env.random_seed'] = 91827
        saved_file.write_text(yaml.safe_dump(saved))
        config = LegacyTrainer(short_test=True).execute()
        self.assertEqual(config.model_config.Param['env.random_seed'], 91827)
        self.assertEqual(config.base_path.base, short)
        self.assertEqual(config.model_module, 'gru')

    def test_new_training_does_not_resolve_legacy_directory(self):
        trainer = LegacyTrainer()
        trainer._kwargs['resume'] = 0
        with patch.object(recovery, 'select_schedule_run', side_effect=AssertionError('not resuming')):
            config = trainer.execute()
        self.assertNotEqual(config.base_path.base, self.original)
        self.assertTrue(self.original.is_dir())

    def test_failure_before_selection_is_still_in_general_history(self):
        shutil.rmtree(self.original)
        with self.assertRaises(FileNotFoundError):
            LegacyTrainer().execute()
        saved = json.loads(next((PATH.lc_machine / 'training_history').glob('*/run.json')).read_text())
        self.assertEqual(saved['status'], 'failed')
        self.assertIsNone(saved['model_path'])

    def test_generated_schedule_records_declaration_campaign_and_dataset(self):
        self.source.write_text('factor_sequence_source: repaired_fixture\nmodel.module: gru\n')
        dataset = self.root / 'frozen'
        generated = {
            'model.module': 'gru', 'input.type': 'data', 'input.factor_sequence.dataset': str(dataset),
        }
        with self.assertRaisesRegex(ValueError, 'archive-only'):
            ModelConfig(schedule_name='gru_day_new_rtn', short_test=False, vb_level='never')
        with patch.object(PATH, 'sched_archive', self.source.parent), patch(
                'src.res.model.config.factor_sequence.worklist.resolve_schedule', return_value=generated):
            cfg = ModelConfig(schedule_name='gru_day_new_rtn', short_test=False, vb_level='never')
        record = cfg.effective_configuration()
        self.assertEqual(record['schedule_inputs']['declaration'], str(self.source))
        self.assertEqual(record['schedule_inputs']['dataset_manifest'], str(dataset / 'manifest.json'))
        entry = record['model']['input.factor_sequence.dataset']
        self.assertEqual(entry['file'], str(PATH.lc_share / 'factor_sequence/repaired_fixture.json'))
        self.assertEqual(entry['layer'], 'generated_factor_sequence_schedule')

    def test_same_scheduler_accepts_new_explicit_constructor_parameters(self):
        scheduler = 'train.trainer.scheduler'
        archived = ModelPath(self.original).conf_file('schedule')
        archived.write_text(archived.read_text() + f'{scheduler}: {{name: step, param: {{step_size: 10}}}}\n')
        cfg = ModelConfig(self.original, short_test=False, vb_level='never',
                          override={scheduler: {'name': 'cycle', 'param': {'step_size_down': 7}}})
        self.assertEqual(cfg.trainer_scheduler['name'], 'cycle')
        self.assertEqual(cfg.trainer_scheduler['param']['step_size_up'], 4)
        self.assertEqual(cfg.trainer_scheduler['param']['step_size_down'], 7)
        self.assertNotIn('step_size', cfg.trainer_scheduler['param'])
        self.assertEqual(cfg.effective_configuration()['model'][scheduler + '.param.step_size_down']['layer'],
                         'runtime_override')

    def test_lifecycle_budget_records_effective_value_and_original_source(self):
        source = PATH.sched / 'phase5_budget.yaml'
        source.write_text(self.source.read_text() + 'train.max_epoch: 60\nmodel.window: 2000\n')
        cfg = start_model(ModelConfig(schedule_name='phase5_budget', stage=1, resume=0, selection=0,
                                      short_test=False, vb_level='never'))
        record = cfg.effective_configuration()['model']
        for key, capped in [('train.max_epoch', 20), ('model.window', 1200)]:
            self.assertEqual(record[key],
                             {'value': capped, 'file': str(source), 'layer': 'current_schedule',
                              'adjusted_by': 'lifecycle_budget'})

    def test_legacy_history_records_winning_layers_without_rewriting_configs(self):
        from src.res.algo import AlgoModule
        from src.res.model.storage.deposition import Deposition

        model_path = ModelPath(self.original)
        model_file = model_path.conf_file('model')
        saved_model = yaml.safe_load(model_file.read_text())
        saved_model['train.max_epoch'] = 11
        saved_model.pop('callbacks.ActivationCheckpointing', None)
        model_file.write_text(yaml.safe_dump(saved_model))
        algo_file = model_path.conf_file('algo.gru')
        saved_algo = yaml.safe_load(algo_file.read_text())
        saved_algo['hidden_dim'] = [7]
        algo_file.write_text(yaml.safe_dump(saved_algo))
        saved_schedule = model_path.conf_file('schedule')
        saved_schedule.write_text(saved_schedule.read_text() + 'model.window: 19\ntrain.max_epoch: 17\n'
                                  + 'algo.gru.hidden_dim: [9]\n')
        self.source.write_text(self.source.read_text() + 'train.max_epoch: 99\n'
                               + 'callbacks.ActivationCheckpointing: {enabled: true}\n')
        expected_files = {file.name: file.read_bytes() for file in model_path.conf().glob('*.yaml')}

        trainer = LegacyTrainer(self.original)
        trainer._config_kwargs['override'] = {'model.window': 21, 'dropout': 0.25}
        legacy_params = {key: value[0] if isinstance(value, (list, tuple)) else value
                         for key, value in saved_algo.items()}
        legacy_params['hidden_dim'] = 7
        legacy_params['input_dim'] = 4
        legacy_params['dropout'] = 0.25
        original = AlgoModule.get_nn('gru', legacy_params, device='cpu')
        archive = model_path.full_path(0, 20240101, 'best') / 'state_dict.pt'
        torch.save(original.state_dict(), archive)
        with history.collect_training_runs() as runs:
            cfg = trainer.execute()
        record, = runs
        loaded = Deposition(cfg.base_path).load_model(0, 20240101, 'best').load('state_dict')
        restored = AlgoModule.get_nn('gru', cfg.model_param[0] | {'input_dim': 4}, device='cpu', state_dict=loaded)
        for key, value in original.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value)
        values = record['effective_configuration']
        self.assertEqual(values['model']['train.max_epoch']['value'], 11)
        self.assertEqual(values['model']['train.max_epoch']['layer'], 'saved_model')
        self.assertEqual(values['model']['train.max_epoch']['file'], str(model_file))
        self.assertEqual(values['model']['model.window']['value'], 21)
        self.assertEqual(values['model']['model.window']['layer'], 'runtime_override')
        recovery = values['model']['callbacks.ActivationCheckpointing']
        self.assertEqual(recovery['file'], str(self.source))
        self.assertEqual(recovery['layer'], 'current_schedule_recovery')
        self.assertTrue(recovery['value']['enabled'])
        self.assertEqual(values['algorithm'][0]['hidden_dim']['file'], str(algo_file))
        self.assertEqual(values['algorithm'][0]['hidden_dim']['value'], 7)
        self.assertEqual(values['algorithm'][0]['dropout']['layer'], 'runtime_override')
        self.assertEqual({file.name: file.read_bytes() for file in model_path.conf().glob('*.yaml')}, expected_files)
        run_file = PATH.lc_machine / 'training_history' / record['run_id'] / 'run.json'
        self.assertEqual(history.TrainingRun.read(run_file)['effective_configuration'], values)


if __name__ == '__main__':
    unittest.main()
