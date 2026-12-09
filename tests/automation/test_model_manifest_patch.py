"""Verify deduplication, approval compatibility, and safe one-time conversion."""
from __future__ import annotations

import gzip
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.automation.artifact_exchange.core import Config
from src.automation.baidu_backup.capture import capture, fingerprint
from src.automation.version_patch import Context
from src.proj import PATH
from src.shared.file_ops import atomic_json
from src.shared.model_manifest import ModelManifest

migration = run_path(str(PATH.main / 'scripts/.version_patch/0.7.28/001_training_metrics.py'))


class ModelManifestTest(unittest.TestCase):
    def test_migration_keeps_approval_digest_weights_and_backup(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        models = root / 'models'
        self.enterContext(patch.object(PATH, 'model', models))
        self.enterContext(patch.object(PATH, 'model_nn', models / 'nn'))
        base = models / 'nn/gru@test'
        weight = base / 'archive/0/20260101/best/state_dict.pt'
        weight.parent.mkdir(parents=True)
        weight.write_bytes(b'trained')
        weight_hash = sha256(weight.read_bytes()).hexdigest()
        epoch = '0:20260101:best'
        effective = {'model': {'name': '配置', 'other': 'x' * 4096}, 'algo': {}, 'boost_head': None}
        nodes = {f'0:{d}:best': {'run_id': str(d), 'effective': effective, 'weights': {'state_dict.pt': weight_hash}}
                 for d in range(20260101, 20260121)}
        nodes['0:20260201:best'] = {'legacy': True}
        target = base / 'metadata/model_manifest.json'
        atomic_json(target, nodes)
        before = target.read_bytes()
        approval = sha256(json.dumps(nodes, sort_keys=True, default=str).encode()).hexdigest()
        evaluation = target.with_name('evaluation_manifest.json')
        atomic_json(evaluation, {'artifacts': approval, 'status': 'passed'})
        self.enterContext(patch.object(Config, 'load', return_value=Config(state=root / 'state',
                                                                            results=root / 'results')))
        ctx = Context(root, '0.7.27', '0.7.28', root / 'patch.log', root / 'backup')
        migration['apply'](ctx)
        self.assertTrue(migration['verify'](ctx))
        compact = target.read_bytes()
        self.assertLess(len(compact), len(before) // 4)
        document = json.loads(compact)
        self.assertEqual(len(document['_storage']['effective_configs']), 1)
        self.assertNotIn('effective', document[epoch])
        self.assertEqual(ModelManifest.read(target).artifact_digest(), approval)
        self.assertEqual(json.loads(evaluation.read_bytes())['artifacts'], approval)
        backup = ctx.backup_dir / 'model-manifests' / target.relative_to(models).with_suffix('.json.gz')
        self.assertEqual(gzip.decompress(backup.read_bytes()), before)
        migration['apply'](ctx)
        self.assertEqual(compact, target.read_bytes())
        self.assertTrue(migration['verify'](ctx))

        key = weight.relative_to(root).as_posix()
        entry = {'path': key, 'offset': 0, 'length': weight.stat().st_size,
                 'fingerprint': fingerprint(weight.stat()), 'sqlite': False}
        captured, = capture(root / 'archive.zip', [entry], lambda name: root / name, lambda: None)
        self.assertEqual(captured['sha256'], weight_hash)

    def test_config_replacement_prunes_old_records_and_rejects_corruption(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / 'model_manifest.json'
        manifest = ModelManifest({})
        manifest.set_node('0:20260101:best', {'effective': {'scales': {2: 0.1, 10: 0.2}}})
        manifest.set_node('0:20260102:best', {'effective': {'training': 'old'}})
        manifest.write(path)
        manifest = ModelManifest.read(path)
        self.assertEqual(manifest.expanded_node('0:20260101:best')['effective'], {'scales': {'2': .1, '10': .2}})
        manifest.nodes.pop('0:20260102:best')
        manifest.write(path)
        document = json.loads(path.read_bytes())
        configs = document['_storage']['effective_configs']
        self.assertEqual(len(configs), 1)
        key = next(iter(configs))
        configs[key] = {'training': 'corrupt'}
        with self.assertRaisesRegex(ValueError, 'configuration failed its checksum'):
            ModelManifest(document)
        del configs[key]
        with self.assertRaisesRegex(ValueError, 'Invalid effective configuration reference'):
            ModelManifest(document)
