"""Exercise v0.7.23 model migration and replay with isolated source and receiver builds."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.automation.artifact_exchange.core import Config, digest
from src.automation.artifact_exchange.model_builds import apply_update
from src.automation.scheduling.training_maintenance import validate_checkpoint
from src.automation.version_patch import load_patch_support
from src.proj import PATH
from src.res.model.util.lifecycle import ModelLifecycle, _digest
from src.res.model.util.model_identity import build_identity
from src.res.model.util.schedule_output import saved_reference
from src.shared.file_ops import atomic_json
from src.shared.model_provenance import metadata_path

migration = load_patch_support('0.7.23', 'model_layout')


class ModelLayoutTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.ctx = SimpleNamespace(root=self.root, backup_dir=self.root / 'backup')
        self.models = self.root / 'models'
        self.config = Config(state=self.root / 'state', results=self.root / 'results', shared_root=self.root / 'share')
        self.enterContext(patch.object(Config, 'load', return_value=self.config))
        self.enterContext(patch.object(PATH, 'model', self.models))
        self.enterContext(patch.object(PATH, 'lc_machine', self.root / 'machine'))
        self.build = dict(name='build20261118.115135.0', fingerprint='a' * 32)

    def test_sources_and_resume_after_an_interrupted_copy(self):
        nn = self.models / 'nn/gru@sample'
        prop = nn / 'logs/property.jsonl'
        prop.parent.mkdir(parents=True)
        prop.write_text(json.dumps({'kind': 'build', **self.build}) + '\n')
        lifecycle = nn / 'configs/lifecycle.yaml'
        atomic_json(lifecycle, {'stage': 'exploration'})
        ticket = dict(model_path=str(nn), config_files={'configs/lifecycle.yaml': digest(lifecycle)})
        weight = nn / 'archive/0/20260101/best/state_dict.pt'
        weight.parent.mkdir(parents=True)
        weight.write_bytes(b'original weight')
        stamp = weight.stat().st_mtime_ns
        manager = ModelLifecycle(nn)
        config = SimpleNamespace(model_config=SimpleNamespace(Param={'model.module': 'gru'}),
                                 algo_config=SimpleNamespace(Param={}), boost_head_config=None,
                                 value_dict={}, module_type='nn', submodels=['best'], transfer_training=False)
        trainer = SimpleNamespace(base_path=SimpleNamespace(base=nn), config=config)
        nodes = [(20260101, 0), (20260201, 0)]
        atomic_json(nn / 'snapshot/model_manifest.json', {'0:20260101:best': {
            'definition': _digest(manager.semantic(manager.snapshot(config))),
            'weights': manager.weights(0, 20260101, 'best')}})
        before = manager.pending_nodes(trainer, nodes)
        self.assertEqual(before, [nodes[1]])
        cache = nn / 'snapshot/basic_test/test_by_date.feather'
        cache.parent.mkdir()
        cache.write_bytes(b'cached stats')
        for folder in ('st/nn@gru@test', 'archive/nn@gru@test.20261029111000', 'linear/fundamentals'):
            atomic_json(self.models / folder / 'configs/schedule_source.json', {'reference': 'linear/test'})
        preview = self.models / 'archive/nn@gru@test.20261029111000/.build-preview-only'
        preview.touch()
        self.assertEqual(build_identity(nn)['fingerprint'], self.build['fingerprint'])
        with patch.object(migration, 'update_state', side_effect=OSError('interrupted')):
            with self.assertRaisesRegex(OSError, 'interrupted'):
                migration.apply(self.ctx)
        self.ctx.backup_dir = self.root / 'retry-backup'
        migration.apply(self.ctx)
        self.assertTrue(migration.verify(self.ctx))
        self.assertTrue(preview.exists())
        self.assertFalse(prop.exists())
        self.assertEqual(build_identity(nn)['fingerprint'], self.build['fingerprint'])
        self.assertEqual(ModelLifecycle.pending_nodes(trainer, nodes), before)
        self.assertEqual(weight.stat().st_mtime_ns, stamp)
        self.assertEqual(cache.read_bytes(), b'cached stats')
        self.assertEqual(saved_reference(SimpleNamespace(base=self.models / 'linear/fundamentals')), 'linear/test')
        validate_checkpoint(ticket, 'config_files')
        self.ctx.backup_dir = self.root / 'repeat'
        migration.apply(self.ctx)
        self.assertTrue(migration.verify(self.ctx))
        self.assertFalse(any(r['moves'] for r in json.loads((self.ctx.backup_dir / migration.PLAN).read_text())))

    def test_received_index_and_late_delivery_share_ordering(self):
        base = self.config.results / 'external/models/archive/host/model' / self.build['name']
        old = 'configs/lifecycle.yaml'
        atomic_json(base / old, {'status': 'ready'})
        run = 'f' * 32
        legacy = 'html/' + run + '.html'
        html = base / legacy
        html.parent.mkdir()
        html.write_text('older capture')
        dest = base / 'logs' / legacy
        dest.parent.mkdir(parents=True)
        dest.write_text('other capture')
        report = base / 'results/study_testing.html'
        report.parent.mkdir()
        report.write_text('<title>research</title>')
        info = dict(stamp='yesterday', sequence=5, package='five', run=run, kind='reports')
        atomic_json(base / 'build.json', dict(build=self.build, host='host', model='model', created_at='yesterday',
                    files={p: dict(**info, path=p, sha256=digest(base / p), size=(base / p).stat().st_size)
                           for p in (old, legacy)}, runs={run: {}}))
        migration.apply(self.ctx)
        self.assertTrue(migration.verify(self.ctx))
        self.assertTrue(report.is_file())
        index = json.loads((base / 'build.json').read_bytes())
        self.assertEqual(index['files']['metadata/lifecycle.yaml']['sequence'], 5)
        self.assertEqual(index['build'], self.build)
        self.assertEqual(dest.read_text(), 'other capture')
        self.assertEqual((base / index['layout_aliases'][legacy]).read_text(), 'older capture')
        staging = self.root / 'packet'
        for seq, name in [(4, old), (6, 'metadata/lifecycle.yaml'), (5, old)]:
            source = staging / name
            atomic_json(source, {'sequence': seq})
            item = dict(path=name, sha256=digest(source), size=source.stat().st_size)
            apply_update(base, staging, dict(id=str(seq), build_sequence=seq, run_id=str(seq), task='model',
                         host='host', model_build=self.build, files=[item]), {name: Path(name)}, {}, normalize=True)
            self.assertFalse((base / old).exists())
            current = json.loads(metadata_path(base, 'lifecycle.yaml').read_text())
            self.assertEqual(current, {'status': 'ready'} if seq == 4 else {'sequence': 6})
        self.assertEqual(list(base.parent.iterdir()), [base])

    def test_conflicting_identity_aborts_preflight(self):
        model = self.models / 'factor/value'
        atomic_json(model / 'logs/property.jsonl', {'build': 'one'})
        atomic_json(model / 'metadata/property.jsonl', {'build': 'two'})
        with self.assertRaisesRegex(ValueError, 'Conflicting model metadata'):
            migration.apply(self.ctx)
        self.assertTrue((model / 'logs/property.jsonl').is_file())
        self.assertFalse((self.config.state / migration.JOURNAL).exists())
