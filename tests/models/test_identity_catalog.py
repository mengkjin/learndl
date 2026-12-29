"""Keep legacy model selection and read-only update scans independent of training."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch


class ModelCatalogTest(TestCase):
    def setUp(self):
        from src.proj import PATH

        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        roots = {f'model_{name}': self.root / name for name in ('nn', 'boost', 'linear', 'st', 'factor')}
        for key, root in roots.items():
            self.enterContext(patch.object(PATH, key, root))
        self.enterContext(patch.multiple(PATH, sched=self.root / 'current', sched_shared=self.root / 'shared',
                                        sched_linear=self.root / 'schedules'))

    def test_legacy_modules_share_identity(self):
        from src.res import experiment_instances as legacy_instances, model_names
        from src.ops import experiment_instances
        from src.res.model.identity import names
        from src.proj.bases import ModuleType

        self.assertIs(model_names, names)
        self.assertIs(legacy_instances, experiment_instances)
        with patch.object(names, 'check_null_module_type', return_value=ModuleType.FACTOR) as fallback:
            self.assertEqual(names.model_module_type('legacy_factor'), 'factor')
            self.assertEqual(names.model_module_type('legacy_nn', lookup_factor=False), '')
            fallback.assert_called_once_with('legacy_factor')

    def test_catalog_order_linear_filter_and_cli_names(self):
        from src.res.model.identity import names
        from src.res.model.identity.catalog import available_models
        from src.res.model.training.trainer import ModelTrainer
        from src.shared.model_provenance import metadata_path

        for folder in ('nn/gru@z', 'nn/.private', 'nn/gru@a', 'boost/lgbm@test', 'linear/live', 'linear/retired',
                       'st/linear@retired', 'st/linear@live', 'st/nn@gru@test', 'factor/test', 'schedules/nested'):
            (self.root / folder).mkdir(parents=True)
        (self.root / 'nn/ignored').touch()
        (self.root / 'schedules/nested/live.yaml').touch()
        for folder in ('linear/live', 'st/linear@live'):
            path = metadata_path(self.root / folder, 'schedule_source.json')
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps({'reference': 'nested/live'}))

        expected = ['nn@gru@a', 'nn@gru@z', 'boost@lgbm@test', 'linear@live']
        short = ['st@linear@live', 'st@nn@gru@test']
        self.assertIs(ModelTrainer.available_models, available_models)
        self.assertEqual(available_models(), expected)
        self.assertEqual(available_models(True), expected + short)
        self.assertEqual(available_models(False, True), expected + ['factor@test'])
        self.assertEqual(available_models(True, True), expected + short + ['factor@test'])
        self.assertCountEqual(names.available_model_directories(), [name.replace('@', '/', 1) for name in expected + short])

    def test_malformed_directory_and_schedule_markers_are_rejected(self):
        from src.res.model.identity.catalog import available_models
        from src.shared.model_provenance import metadata_path

        malformed = self.root / 'nn/missing_module'
        malformed.mkdir(parents=True)
        with self.assertRaises(AssertionError):
            available_models()
        malformed.rmdir()
        folder = self.root / 'linear/test'
        folder.mkdir(parents=True)
        marker = metadata_path(folder, 'schedule_source.json')
        marker.parent.mkdir()
        marker.write_text('{}')
        with self.assertRaises(KeyError):
            available_models()

    def test_isolated_scan(self):
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from tests.models.test_identity_catalog import ModelCatalogTest
from src.res.model.identity import names
assert names.split_full_name('st@nn@gru@test@2') == ('st', 'nn', 'gru', 'test', '2')
assert names.split_full_name('factor@myfactor')[1] == 'factor'
assert names.model_module_type('unknown_legacy', lookup_factor=False) == ''
from src.res.model.identity.catalog import available_models
test = ModelCatalogTest()
try:
    test.setUp()
    assert available_models() == []
    for package in ('torch', 'pandas', 'src.res.model.core', 'src.res.model.config'):
        assert package not in sys.modules, package
    test.scan_with_receipts()
finally:
    test.doCleanups()
for package in ('src.res.model.callback', 'src.res.model.runtime.trainer', 'src.res.model.model_module',
                'src.res.model.training', 'src.res.factor'):
    assert package not in sys.modules, package
"""], cwd=Path(__file__).resolve().parents[2], timeout=60, check=True)

    def scan_with_receipts(self):
        import pandas as pd

        from src.res.model.workflow import model_update as job
        from src.res.model.evaluation.coverage import STAT_COLS

        name = 'nn@gru@sample'
        base = self.root / 'nn/gru@sample'
        for rel in ('configs/model.yaml', 'archive/0/20240104/best/state_dict.pt', 'results/basic_test.xlsx'):
            path = base / rel
            path.parent.mkdir(parents=True)
            path.write_bytes(b'sample')
        pred = base / 'snapshot/pred_recorder/preds/0.20240104.20240105.20240105.feather'
        pred.parent.mkdir(parents=True)
        data = {'date': [20240105], 'submodel': ['best'], 'model_num': [0]}
        pd.DataFrame(data).to_feather(pred)
        stats = base / 'snapshot/basic_test/test_by_date.feather'
        stats.parent.mkdir(parents=True)
        pd.DataFrame(data | {col: [0.1] for col in STAT_COLS}).to_feather(stats)
        config = Mock(beg_date=20240104, model_num_list=[0], submodels=['best'], Param={}, input_hidden_types=[],
                      module_type='nn', boost_head_config=None, callbackes=['BasicTestResult'])
        config.model_config = MagicMock(beg_date=20240104, end_date=20240105, input_type='final')
        with (patch.object(job, 'ModelConfig', return_value=config),
              patch.object(job, 'model_update_session', return_value=20240105),
              patch.object(job.CALENDAR, 'updated', return_value=20240105),
              patch.object(job.CALENDAR, 'td', return_value=20240105),
              patch.object(job.CALENDAR, 'range', return_value=[20240104, 20240105]),
              patch.object(job.ModelLifecycle, 'registrations', return_value=[]),
              patch.object(job.ModelLifecycle, 'training_nodes', return_value=[20240104])):
            self.assertEqual(job.scan_model_updates(models=[]), [])
            self.assertEqual(job.scan_model_updates(production_only=True), [])
            plan, = job.scan_model_updates()
            self.assertEqual((plan['model'], plan['reason']), (name, 'current'))
            receipt = base / 'snapshot/test_resume.json'
            marker = json.dumps({'state': 'writing', 'nodes': [[20240104, 0]]})
            receipt.write_text(marker)
            blocked, = job.scan_model_updates([name, name])
            self.assertEqual(blocked['missing_tests'], [20240105])
            self.assertEqual(receipt.read_text(), marker)
