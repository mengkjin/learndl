"""Exercise the lazy model factories through real standalone call sites."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

__all__ = ['ModelCompositionTest']


class ModelCompositionTest(TestCase):
    def test_lazy_immutable_factories(self):
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from src.res.model.bindings import factories
from src.res.model.composition import DEFAULT_FACTORIES
assert factories is DEFAULT_FACTORIES
try:
    factories.predictor = None
except AttributeError:
    pass
else:
    raise AssertionError('component factories can be replaced at runtime')
for module in ('src.res.model.training', 'src.res.model.workflow', 'src.res.model.core',
               'src.res.model.prediction', 'src.res.model.lifecycle', 'torch', 'pandas'):
    assert module not in sys.modules, module
"""], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)

    def test_standalone_predictor_components_are_bound_per_config(self):
        from src.res.model.config.config import ModelConfig
        from src.res.model.prediction.module.linear import LinearPredictor
        from src.res.model.prediction.predictor_model import PredictorModel

        config = Mock(spec=ModelConfig, module_type='linear', boost_head=None, indent=0, vb_level=0)
        a = PredictorModel.initialize(config)
        b = PredictorModel.initialize(config)
        self.assertIsInstance(a, LinearPredictor)
        self.assertIs(a.config, config)
        self.assertIs(a.status, a.status)
        self.assertIsNot(a.status, b.status)
        self.assertIs(a.data.config, config)
        self.assertFalse(a.bounded_with_trainer)

    def test_path_loading_and_archive_guards(self):
        from src.proj import PATH
        from src.res.model.config import config
        from src.res.model.core.model_path import ModelPath, PredictorPath
        from src.ops.model_management import policy

        with TemporaryDirectory() as tmp, patch.object(PATH, 'model_nn', Path(tmp).resolve() / 'nn'):
            path = PredictorPath('nn@gru@sample', 0)
            self.assertIs(path.to_model().path, path)
            with patch.object(config, 'ModelConfig') as load:
                self.assertIs(path.load_config(), load.return_value)
                load.assert_called_once_with(path.base, stage=0, resume=1)
            path.base.mkdir(parents=True)
            with (patch.object(policy, 'check_references', side_effect=ValueError('active reference')),
                  self.assertRaisesRegex(ValueError, 'active reference')):
                path.move_to_archive()
            self.assertTrue(path.base.is_dir())
            with patch.object(PATH, 'model_archive', Path(tmp).resolve() / 'archive'):
                self.assertIsNone(ModelPath.resume_from_archive(path.full_name))

    def test_batch_generation_defers_the_data_loader(self):
        from src.res.model.core.batch import BatchInput
        from src.res.model.data import application

        with patch.object(application, 'sample_batch') as sample:
            self.assertIsInstance(BatchInput.generate('random'), BatchInput)
            sample.assert_not_called()
            self.assertIs(BatchInput.generate('day', 2), sample.return_value)
            sample.assert_called_once_with('day', 2)

    def test_lifecycle_and_setup_share_the_same_reentrant_lock(self):
        from src.res.model.lifecycle.manager import ModelLifecycle
        from src.res.model.core.build_state import BuildState
        from src.res.model.lifecycle.state import LifecycleState

        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            with (ModelLifecycle(base).lock(), patch('src.res.model.core.build_state.portalocker.Lock') as second,
                  BuildState(base).lock(existing_only=True), LifecycleState(base).lock(existing_only=True)):
                second.assert_not_called()
