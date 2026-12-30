"""Hidden input selection is exact in interactive and headless training alike."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

import numpy as np
import polars as pl
import torch

from src.proj import PATH
from src.res.model.prediction.predictor import ArchivedPredictorModel
from src.res.model.lifecycle.preparation import start_model
from src.res.model.config.config import ModelConfig
from src.res.model.core.model_path import ModelPath
from src.res.model.core.batch import BatchData, BatchOutput, BatchInput
from src.res.model.data.data_module import DataModule
from src.res.model.lifecycle import hidden_source
from src.shared.model_manifest import ModelManifest
from src.shared.model_provenance import metadata_path, read_properties


class HiddenSourceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        for key, relative in [('model', 'models'), ('model_nn', 'models/nn'),
                              ('model_boost', 'models/boost'), ('model_st', 'models/st'),
                              ('model_archive', 'models/archive'), ('lc_machine', 'machine')]:
            folder = self.root / relative
            folder.mkdir(parents=True, exist_ok=True)
            self.enterContext(patch.object(PATH, key, folder))
        schedules = self.root / 'schedules'
        schedules.mkdir()
        (schedules / 'gru_day_new_rtn.yaml').write_text('model.module: gru\ninput.data.types: day\n')
        self.enterContext(patch.object(PATH, 'sched', schedules))
        self.enterContext(patch.object(ModelPath, 'log_operation'))
        self.prompt = self.enterContext(patch('builtins.input', side_effect=AssertionError('No input allowed')))
        config = start_model(ModelConfig(schedule_name='gru_day_new_rtn', stage=1, resume=0, selection=0,
                                         short_test=False, vb_level='never'))
        self.base = config.base_path.base
        self.checkpoint = self.base / 'archive/0/20240101/best/state_dict.pt'
        self.checkpoint.parent.mkdir(parents=True)
        torch.save({'weight': torch.ones(1)}, self.checkpoint)

    def load(self, reference='gru@gru_day_new_rtn@1@0@best'):
        return ArchivedPredictorModel.from_model_str(reference)

    def cached_source(self):
        source = self.load()
        source.__dict__['data'] = SimpleNamespace(
            early_test_dates=[], storage=SimpleNamespace(del_group=Mock()))

        def batches(dates, model_date, **kwargs):
            for date in dates:
                inputs = SimpleNamespace(secid=np.array([20, 10]), date=np.array([date, date]), date0=date)
                output = BatchOutput((torch.tensor([[2., 20.], [1., 10.]]),
                                      {'hidden': torch.tensor([[200.], [100.]])}))
                yield BatchData(cast(BatchInput, inputs), output)

        iterator = self.enterContext(patch.object(source, 'iter_batch_data', side_effect=batches))
        return source, iterator

    def test_hidden_predictions_have_separate_caches_and_one_forward_pass(self):
        source, iterator = self.cached_source()
        frame = source.hidden_values([20240102], 20240101, include_pred=True, async_save=False)
        self.assertEqual(iterator.call_count, 1)
        self.assertEqual(iterator.call_args.args, ([20240102], 20240101))
        self.assertEqual(iterator.call_args.kwargs['model_num'], 0)
        self.assertEqual(iterator.call_args.kwargs['submodel'], 'best')
        hidden = pl.read_ipc(source.hidden_values_path(0, 20240101, 'best'))
        pred = pl.read_ipc(source.pred_values_path(0, 20240101, 'best'))
        self.assertEqual(set(hidden.columns), {'secid', 'date', 'hidden.0'})
        self.assertEqual(set(pred.columns), {'secid', 'date', 'pred.0', 'pred.1'})
        self.assertEqual(frame.sort('secid')['pred.0'].to_list(), [1., 2.])
        iterator.reset_mock()
        source.hidden_values([20240102], 20240101, include_pred=True, async_save=False)
        iterator.assert_not_called()

    def test_existing_hidden_is_preserved_when_prediction_cache_is_missing(self):
        source, iterator = self.cached_source()
        source.hidden_values([20240102], 20240101, async_save=False)
        path = source.hidden_values_path(0, 20240101, 'best')
        original = path.read_bytes()
        iterator.reset_mock()
        frame = source.hidden_values([20240102], 20240101, include_pred=True, async_save=False)
        iterator.assert_called_once()
        self.assertEqual(path.read_bytes(), original)
        self.assertIn('pred.1', frame.columns)

    def test_partial_prediction_cache_only_recomputes_missing_dates(self):
        source, iterator = self.cached_source()
        source.hidden_values([20240102, 20240103], 20240101, async_save=False)
        source.pred_values([20240102], 20240101, async_save=False)
        iterator.reset_mock()
        source.hidden_values([20240102, 20240103], 20240101, include_pred=True, async_save=False)
        self.assertEqual(iterator.call_args.args[0], [20240103])
        pred = pl.read_ipc(source.pred_values_path(0, 20240101, 'best'))
        self.assertEqual(pred.height, 4)
        self.assertEqual(pred.select(['secid', 'date']).unique().height, 4)

    def test_hidden_only_does_not_read_or_create_prediction_cache(self):
        source, _ = self.cached_source()
        frame = source.hidden_values([20240102], 20240101, include_pred=False, async_save=False)
        self.assertEqual(set(frame.columns), {'secid', 'date', 'hidden.0'})
        self.assertFalse(source.pred_values_path(0, 20240101, 'best').exists())

    def test_prediction_refresh_preserves_other_dates_and_hidden_file(self):
        source, iterator = self.cached_source()
        source.hidden_values([20240102, 20240103], 20240101, include_pred=True, async_save=False)
        hidden_path = source.hidden_values_path(0, 20240101, 'best')
        original = hidden_path.read_bytes()
        pred_path = source.pred_values_path(0, 20240101, 'best')
        pl.read_ipc(pred_path, memory_map=False).with_columns(pl.lit(-1.).alias('pred.0')).write_ipc(pred_path)
        iterator.reset_mock()
        frame = source.pred_values([20240102], 20240101, load_first=False, async_save=False)
        self.assertEqual(iterator.call_args.args[0], [20240102])
        self.assertEqual(frame.filter(pl.col('date') == 20240102)['pred.0'].to_list(), [1., 2.])
        self.assertEqual(frame.filter(pl.col('date') == 20240103)['pred.0'].to_list(), [-1., -1.])
        self.assertEqual(hidden_path.read_bytes(), original)

    def test_hidden_block_aligns_prediction_features_by_stock_and_date(self):
        source, iterator = self.cached_source()
        source.hidden_values([20240102], 20240101, include_pred=True, async_save=False)
        pred_path = source.pred_values_path(0, 20240101, 'best')
        pl.read_ipc(pred_path, memory_map=False).reverse().write_ipc(pred_path)
        iterator.reset_mock()
        block = source.hidden_block([20240102], 20240101, include_pred=True,
            align_secid=[10, 20], align_date=[20240102], feature_prefix=False, async_save=False)
        iterator.assert_not_called()
        self.assertEqual(set(block.feature), {'hidden.0', 'pred.0', 'pred.1'})
        pred_index = list(block.feature).index('pred.0')
        self.assertEqual(block.values[:, 0, 0, pred_index].tolist(), [1., 2.])

    def test_hidden_prediction_option_defaults_true_and_can_be_disabled(self):
        config = self.load().config
        self.assertTrue(config.input_hidden_include_pred)
        config.model_config.Param['input.special.hidden.include_pred'] = False
        self.assertFalse(config.input_hidden_include_pred)

    def test_empty_request_does_not_infer_or_write(self):
        source, iterator = self.cached_source()
        self.assertTrue(source.hidden_values([], 20240101, include_pred=True).is_empty())
        self.assertTrue(source.pred_values([], 20240101).is_empty())
        iterator.assert_not_called()

    def test_prediction_cache_is_specific_to_checkpoint_date(self):
        source, iterator = self.cached_source()
        source.pred_values([20240102], 20240101, async_save=False)
        iterator.reset_mock()
        source.pred_values([20240102], 20240201, async_save=False)
        self.assertEqual(iterator.call_args.args, ([20240102], 20240201))
        self.assertTrue(source.pred_values_path(0, 20240101, 'best').exists())
        self.assertTrue(source.pred_values_path(0, 20240201, 'best').exists())
        self.assertFalse(source.hidden_values_path(0, 20240101, 'best').exists())

    def test_data_module_appends_scores_only_when_enabled(self):
        source, _ = self.cached_source()
        key = 'gru@gru_day_new_rtn@1@0@best'
        loader = SimpleNamespace(
            input_type='combo', input_keys_hidden=[key],
            stage='test', predictor_type=ArchivedPredictorModel,
            y_date=np.array([20240102]), step_idx=np.array([0]), model_date=20240102,
            config=SimpleNamespace(input_hidden_include_pred=False, update_data_param=Mock(),
                                   base_path=source.path, value_dict={'hidden_sources': [source.bound_hidden_source]}),
            datas=SimpleNamespace(secid=np.array([10, 20]), date=np.array([20240102]), x={}))
        with (patch('src.res.model.lifecycle.hidden_plan.hold_hidden_sources', return_value=nullcontext()),
              patch.object(ArchivedPredictorModel, 'from_hidden_source', return_value=source),
              patch.object(ArchivedPredictorModel, 'from_model_str', side_effect=AssertionError('Name resolution'))):
            DataModule.setup_loader_inputs_hidden(cast(DataModule, loader))
            self.assertEqual(len(loader.datas.x[key].feature), 1)
            loader.config.input_hidden_include_pred = True
            DataModule.setup_loader_inputs_hidden(cast(DataModule, loader))
            self.assertEqual(len(loader.datas.x[key].feature), 3)
            self.assertTrue(any(name.endswith('.pred.1') for name in loader.datas.x[key].feature))
        self.assertEqual(loader.config.update_data_param.call_count, 2)

    def downstream_config(self, *references: str):
        schedule = PATH.sched / 'regression_hidden.yaml'
        schedule.write_text('model.module: lgbm\ninput.type: hidden\ninput.hidden.types:\n'
                            + ''.join(f'  - {reference}\n' for reference in references))
        return ModelConfig(schedule_name='regression_hidden', stage=1, resume=0, selection=0,
                           short_test=False, vb_level='never')

    def test_binding_survives_alias_and_refuses_same_name_replacement(self):
        ref = 'gru@gru_day_new_rtn@0@best'
        config = start_model(self.downstream_config(ref))
        downstream = config.base_path
        binding_path = metadata_path(downstream.base, 'hidden_sources.json')
        saved = binding_path.read_bytes()
        old = hidden_source.resolve_hidden_sources(downstream, [ref], phase='test')[0]
        alternative = hidden_source.resolve_hidden_sources(downstream, ['gru@gru_day_new_rtn'], phase='test')[0]
        self.assertEqual(old.binding, alternative.binding)
        renamed = self.base.with_name('gru@renamed@2')
        self.base.rename(renamed)
        shutil.copytree(renamed, self.base)
        identity = metadata_path(self.base, 'property.jsonl')
        identity.write_text(identity.read_text().replace(old.fingerprint, 'a' * 32))
        recovered = hidden_source.resolve_hidden_sources(downstream, [ref], phase='test')[0]
        self.assertEqual(recovered.path.base, renamed)
        self.assertEqual(recovered.feature_prefix, 'gru@gru_day_new_rtn@0@best')
        self.assertEqual(binding_path.read_bytes(), saved)
        shutil.rmtree(renamed)
        with self.assertRaises(hidden_source.HiddenSourceError) as raised:
            hidden_source.resolve_hidden_sources(downstream, [ref], phase='test')
        self.assertEqual(raised.exception.issues[0].code, 'replaced')
        self.assertEqual(raised.exception.issues[0].observed, old.binding['build'] | {'fingerprint': 'a' * 32})

    def test_multisource_setup_writes_no_partial_binding(self):
        config = self.downstream_config('gru@gru_day_new_rtn', 'gru@missing', 'gru@also_missing')
        with self.assertRaises(hidden_source.HiddenSourceError) as raised:
            start_model(config)
        self.assertEqual([issue.input_index for issue in raised.exception.issues], [2, 3])
        self.assertFalse(metadata_path(config.base_path.base, 'hidden_sources.json').exists())

    def test_binding_detects_ambiguous_archive_preview_and_incomplete(self):
        ref = 'gru@gru_day_new_rtn'
        config = start_model(self.downstream_config(ref))
        duplicate = self.base.with_name(self.base.name + '@2')
        shutil.copytree(self.base, duplicate)

        def expect(code: str):
            with self.assertRaises(hidden_source.HiddenSourceError) as raised:
                hidden_source.resolve_hidden_sources(config.base_path, [ref], phase='test')
            self.assertEqual(raised.exception.issues[0].code, code)

        expect('ambiguous')
        shutil.rmtree(duplicate)
        self.checkpoint.unlink()
        expect('incomplete')
        self.checkpoint.write_bytes(b'checkpoint')
        archived = PATH.model_archive / 'nn@gru@gru_day_new_rtn.20261211090000'
        self.base.rename(archived)
        expect('archived')
        (archived / '.build-preview-only').touch()
        expect('missing')

    def test_locked_recheck_stops_a_replacement_before_cache_io(self):
        ref = 'gru@gru_day_new_rtn'
        config = start_model(self.downstream_config(ref))
        sources = hidden_source.resolve_hidden_sources(config.base_path, [ref], phase='test')
        identity = metadata_path(self.base, 'property.jsonl')
        identity.write_text(identity.read_text().replace(sources[0].fingerprint, 'b' * 32))
        with self.assertRaisesRegex(hidden_source.HiddenSourceError, 'replaced'):
            with hidden_source.hold_hidden_sources(config.base_path, sources, phase='test'):
                self.fail('The replaced source was opened')

    def test_normal_resume_and_test_stop_before_opening_hidden_features(self):
        from src.proj import Load
        from src.res.model.training.trainer import ModelTrainer

        ref = 'gru@gru_day_new_rtn'
        model = start_model(self.downstream_config(ref)).base_path
        shutil.rmtree(self.base)
        with (patch.object(Load, 'polars') as load, patch.object(DataModule, 'load_data') as data,
              patch.object(ArchivedPredictorModel, 'iter_batch_data') as infer):
            for entry in (ModelTrainer.resume_train, ModelTrainer.test):
                with self.subTest(entry=entry.__name__), self.assertRaisesRegex(hidden_source.HiddenSourceError,
                                                                                'missing'):
                    entry(model.full_name, html_catcher=False, short_test=False)
            load.assert_not_called()
            data.assert_not_called()
            infer.assert_not_called()

    def test_named_prediction_treats_source_lock_as_retryable(self):
        from portalocker.exceptions import LockException
        from src.res.model.lifecycle.manager import ModelLifecycle

        source = self.load()
        with (patch.object(ModelLifecycle, 'lock', side_effect=LockException('busy')),
              self.assertRaises(hidden_source.HiddenSourceError) as error):
            source.pred_values([20240102], 20240101, async_save=False)
        self.assertTrue(error.exception.issues[0].retryable)

    def test_named_prediction_cache_reloads_when_leaf_weights_change(self):
        source, iterator = self.cached_source()
        source.pred_values([20240102], 20240101, async_save=False)
        source.pred_values([20240102], 20240101, async_save=False)
        self.assertEqual(iterator.call_count, 1)
        torch.save({'weight': torch.zeros(1)}, self.checkpoint)

        def changed(dates, model_date, **options):
            source.__dict__['data'] = SimpleNamespace(
                early_test_dates=[], storage=SimpleNamespace(del_group=Mock()))
            return batches(dates, model_date, **options)

        batches = iterator.side_effect
        iterator.side_effect = changed
        source.pred_values([20240102], 20240101, async_save=False)
        self.assertEqual(iterator.call_count, 2)

    def test_changed_checkpoint_uses_a_new_cache_path(self):
        ref = 'gru@gru_day_new_rtn'
        config = start_model(self.downstream_config(ref))
        source = hidden_source.resolve_hidden_sources(config.base_path, [ref], phase='test')[0]
        pinned = ArchivedPredictorModel.from_hidden_source(source)
        original = pinned.hidden_values_path(0, 20240101, 'best')
        self.assertNotEqual(original, self.load().hidden_values_path(0, 20240101, 'best'))
        torch.save({'weight': torch.zeros(1)}, self.checkpoint)
        self.assertNotEqual(original, pinned.hidden_values_path(0, 20240101, 'best'))

    def test_legacy_adoption_preserves_old_manifest_and_round_trips_without_snapshot(self):
        from src.ops.model_management.build_archive import pack_build, restore_build

        ref = 'gru@gru_day_new_rtn'
        config = start_model(self.downstream_config(ref))
        downstream = config.base_path
        binding = metadata_path(downstream.base, 'hidden_sources.json')
        binding.unlink()
        manifest_path = metadata_path(downstream.base, 'model_manifest.json')
        manifest = ModelManifest({'0:20240101:best': {'weights': {'boost_dict.pt': 'old'}}})
        manifest.write(manifest_path)
        before = manifest_path.read_bytes()
        identity = read_properties(metadata_path(downstream.base, 'property.jsonl'))['build']
        build = read_properties(metadata_path(self.base, 'property.jsonl'))['build']
        source = {key: build[key] for key in ('name', 'fingerprint')}
        with self.assertRaisesRegex(hidden_source.HiddenSourceError, 'legacy_unbound'):
            start_model(ModelConfig(downstream, stage=2, resume=0, selection=0, short_test=False))
        evidence = {'1': 'historical test receipt that names the complete fingerprint'}
        for _ in range(2):
            hidden_source.adopt_hidden_sources(downstream, [ref], identity['fingerprint'], [source], evidence)
        start_model(ModelConfig(downstream, stage=2, resume=0, selection=0, short_test=False))
        self.assertEqual(before, manifest_path.read_bytes())
        package = self.root / 'packed.zip'
        archive_identity = {'host': 'test', 'build': identity['name'], 'fingerprint': identity['fingerprint']}
        pack_build(downstream.base, package, archive_identity, include_snapshot=False)
        restored = self.root / 'restored'
        restore_build(package, restored, archive_identity)
        self.assertEqual(binding.read_bytes(), metadata_path(restored, 'hidden_sources.json').read_bytes())

    def test_five_retirements_use_exact_fingerprints(self):
        registry = json.loads((PATH.conf / 'model/retired_builds.json').read_text())
        self.assertEqual(len(registry), 5)
        for fingerprint, row in registry.items():
            model = ModelPath(row['model'])
            with self.subTest(model=row['model']), self.assertRaises(hidden_source.HiddenSourceError) as raised:
                hidden_source.check_retired(model, phase='test', build=fingerprint)
            self.assertEqual(raised.exception.issues[0].code, 'retired')
            hidden_source.check_retired(model, phase='test', build='0' * 32)

    def test_explicit_replacement_starts_with_no_old_weights(self):
        from src.res.model.training.trainer import ModelTrainer
        from src.ops.model_management.hidden_source_admin import _replace

        ref = 'gru@gru_day_new_rtn'
        original = start_model(self.downstream_config(ref)).base_path
        previous = original.archive(0, 20240101, 'best') / 'boost_dict.pt'
        previous.parent.mkdir(parents=True)
        previous.write_bytes(b'historical weights')
        target = ModelPath('boost@lgbm@replacement')
        identity = read_properties(metadata_path(original.base, 'property.jsonl'))['build']
        source = hidden_source.resolve_hidden_sources(original, [ref], phase='test')[0]
        with patch.object(ModelTrainer, 'GO') as go:
            _replace(original, identity['fingerprint'], target, {
                'references': [ref], 'builds': [source.binding['build']],
            })
        self.assertEqual(go.call_args.kwargs['resume'], 0)
        self.assertEqual(go.call_args.kwargs['stage'], 0)
        self.assertNotEqual(read_properties(metadata_path(target.base, 'property.jsonl'))['build']['fingerprint'],
                            identity['fingerprint'])
        self.assertEqual(previous.read_bytes(), b'historical weights')
        self.assertFalse(list(target.archive().rglob('*.pt')))
        config = start_model(ModelConfig(target, stage=0, resume=0, selection=0, short_test=False))
        self.assertEqual(config.input_hidden_types, [ref])

    def test_replacement_keeps_declared_directory_and_build_after_source_rename(self):
        from src.res.model.training.trainer import ModelTrainer
        from src.ops.model_management.hidden_source_admin import _replace

        ref = 'gru@gru_day_new_rtn'
        origin = start_model(self.downstream_config(ref)).base_path
        original = hidden_source.resolve_hidden_sources(origin, [ref], phase='test')[0]
        moved = self.base.with_name('gru@renamed@2')
        self.base.rename(moved)
        shutil.copytree(moved, self.base)
        identity = metadata_path(self.base, 'property.jsonl')
        identity.write_text(identity.read_text().replace(original.fingerprint, 'a' * 32))
        target = ModelPath('boost@lgbm@replacement')
        fingerprint = read_properties(metadata_path(origin.base, 'property.jsonl'))['build']['fingerprint']

        def setup(**options):
            return start_model(ModelConfig(options['base_path'], stage=options['stage'], resume=options['resume'],
                                           selection=options['selection'], short_test=False,
                                           prepared_build=options['prepared_build'], preserve_saved_config=True))

        with patch.object(ModelTrainer, 'GO', side_effect=setup) as go:
            _replace(origin, fingerprint, target, {'references': [ref], 'builds': [original.binding['build']]})
        self.assertEqual(go.call_count, 1)
        self.assertFalse(target.base.with_name(target.base.name + '@2').exists())
        actual = hidden_source.resolve_hidden_sources(target, [ref], phase='test')[0]
        self.assertEqual(actual.fingerprint, original.fingerprint)
        self.assertEqual(actual.path.base, moved)

    def test_final_prediction_checks_retirement_before_full_cache_hit(self):
        from src.res.model.lifecycle.final_source import FinalSource

        path = start_model(self.downstream_config('gru@gru_day_new_rtn')).base_path
        archive = path.archive(0, 20240101, 'best')
        archive.mkdir(parents=True)
        (archive / 'boost_dict.pt').write_bytes(b'test weights')
        cache = path.snapshot('pred_values', '0.20240101.best.feather')
        cache.parent.mkdir(parents=True)
        pl.DataFrame({'secid': [123], 'date': [20240102], 'pred.0': [12.5]}).write_ipc(cache)
        fingerprint = read_properties(metadata_path(path.base, 'property.jsonl'))['build']['fingerprint']
        hidden_source.retire_hidden_build(path, fingerprint, 'Regression fixture')
        with self.assertRaisesRegex(hidden_source.HiddenSourceError, 'retired'):
            FinalSource.parse('model_pred@lgbm@regression_hidden@0@best@pred.0').frame([20240102])

    def test_historical_input_identity_uses_selected_content_only(self):
        from src.res.model.lifecycle.hidden_provenance import node_inputs

        ref = 'gru@gru_day_new_rtn'
        model = start_model(self.downstream_config(ref)).base_path
        sources = hidden_source.resolve_hidden_sources(model, [ref], phase='test')
        baseline = node_inputs(model, sources, 20240201)

        def add_node(date):
            folder = self.checkpoint.parent.parent.parent / str(date) / 'best'
            folder.mkdir(parents=True)
            shutil.copyfile(self.checkpoint, folder / self.checkpoint.name)

        add_node(20240301)
        self.assertEqual(node_inputs(model, sources, 20240201), baseline)
        add_node(20240115)
        changed = node_inputs(model, sources, 20240201)
        self.assertEqual(changed[0]['date'], 20240115)
        self.assertNotEqual(changed, baseline)

    def test_multiple_folders_keep_explicit_directory_and_module(self):
        other = self.base.with_name(self.base.name + '@2')
        shutil.copytree(self.base, other)
        # A same-named Boost folder must not affect the explicitly specified GRU.
        shutil.copytree(self.base, PATH.model_boost / 'lgbm@gru_day_new_rtn')
        for ref, expected in [('gru@gru_day_new_rtn@1@0@best', self.base),
                              ('gru@gru_day_new_rtn', self.base),
                              ('gru@gru_day_new_rtn@1', self.base),
                              ('gru@gru_day_new_rtn@2', other),
                              ('nn@gru@gru_day_new_rtn', self.base),
                              ('gru@gru_day_new_rtn@2@0@best', other),
                              ('gru@gru_day_new_rtn@0@best', self.base),
                              ('nn@gru@gru_day_new_rtn@2@0@best', other)]:
            with self.subTest(reference=ref):
                model = self.load(ref)
                self.assertEqual(model.path.base, expected)
                self.assertEqual(model.config.base_path.base, expected)
                self.assertEqual(model.config.base_path.model_module, 'gru')
                self.assertEqual(model.path.use_model_nums.tolist(), [0])
                self.assertEqual(model.path.use_submodel, 'best')
        self.prompt.assert_not_called()

    def test_missing_directory_never_falls_back_to_another_index(self):
        self.base.rename(self.base.with_name(self.base.name + '@2'))
        for ref in ('gru@gru_day_new_rtn@1@0@best', 'gru@gru_day_new_rtn@0@best',
                    'gru@gru_day_new_rtn'):
            with self.assertRaisesRegex(FileNotFoundError, 'directory does not exist'):
                self.load(ref)
        self.assertFalse(self.base.exists())
        self.prompt.assert_not_called()

    def test_legacy_number_is_not_a_directory_index(self):
        other = self.base.with_name(self.base.name + '@2')
        shutil.copytree(self.base, other)
        with self.assertRaisesRegex(FileNotFoundError, 'model number 2'):
            self.load('gru@gru_day_new_rtn@2@best')
        self.assertEqual(self.load('gru@gru_day_new_rtn@2@0@best').path.base, other)

    def test_missing_model_number_submodel_or_checkpoint_fails(self):
        with self.assertRaisesRegex(FileNotFoundError, 'model number 1'):
            self.load('gru@gru_day_new_rtn@1@1@best')
        with self.assertRaisesRegex(FileNotFoundError, 'checkpoint does not exist'):
            self.load('gru@gru_day_new_rtn@1@0@swalast')
        self.checkpoint.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'checkpoint does not exist'):
            self.load()
        self.prompt.assert_not_called()

    def test_missing_or_corrupt_saved_config_fails_without_default_fallback(self):
        config = self.base / 'configs/algo.gru.yaml'
        config.write_text('not a mapping')
        with self.assertRaisesRegex(ValueError, 'configuration is corrupt'):
            self.load()
        config.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'configuration is missing'):
            self.load()
        self.prompt.assert_not_called()

    def test_model_dates_belong_to_selected_number(self):
        other = self.base / 'archive/1/20250101/best/state_dict.pt'
        other.parent.mkdir(parents=True)
        torch.save({'weight': torch.ones(1)}, other)
        self.assertEqual(self.load().model_dates.tolist(), [20240101])
        self.assertEqual(self.load('gru@gru_day_new_rtn@1@1@best').model_dates.tolist(), [20250101])

    def test_reference_requires_module_and_valid_optional_suffix(self):
        for reference in ('gru_day_new_rtn', 'gru@gru_day_new_rtn@best',
                          'gru@gru_day_new_rtn@0', 'gru@gru_day_new_rtn@1@all@best',
                          'gru@gru_day_new_rtn@0@0@best', 'gru@gru_day_new_rtn@1@-1@best',
                          'boost@gru@gru_day_new_rtn@1@0@best', 'unknown_module@name@1@0@best'):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                self.load(reference)
        self.prompt.assert_not_called()


if __name__ == '__main__':
    unittest.main()
