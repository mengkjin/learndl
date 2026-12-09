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

from src.automation.artifact_exchange.core import Config, digest
from src.automation.artifact_exchange.model_builds import INDEX, PENDING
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

    def test_retry_after_source_rewrite_checks_original_across_attempts(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        models = root / 'models'
        self.enterContext(patch.object(PATH, 'model', models))
        self.enterContext(patch.object(PATH, 'model_nn', models / 'nn'))
        cfg = Config(state=root / 'state', results=root / 'results')
        self.enterContext(patch.object(Config, 'load', return_value=cfg))
        path = models / 'nn/gru@test/metadata/model_manifest.json'
        atomic_json(path, {'node': {'effective': {'width': 4}, 'weights': {'w': 'original'}}})
        original = path.read_bytes()
        ctx = Context(root, '0.7.27', '0.7.28', root / 'log', root / 'first/backup')
        support = migration['_manifests']
        write = support.atomic_json

        def interrupt_report(target, value):
            if target.name == support.REPORT:
                raise InterruptedError
            write(target, value)

        with patch.object(support, 'atomic_json', side_effect=interrupt_report), self.assertRaises(InterruptedError):
            support.apply(ctx)
        compact = path.read_bytes()
        altered = json.loads(compact)
        altered['node']['weights'] = {}
        atomic_json(path, altered)
        retry = Context(root, '0.7.27', '0.7.28', root / 'retry.log', root / 'second/backup')
        with self.assertRaisesRegex(ValueError, 'approval checksum changed'):
            support.apply(retry)
        path.write_bytes(compact)
        support.apply(retry)
        self.assertTrue(support.verify(retry))
        evidence = json.loads((retry.backup_dir / support.REPORT).read_bytes())[str(path)]
        self.assertEqual(gzip.decompress(Path(evidence['backup']).read_bytes()), original)

    def test_external_index_recovery_keeps_build_and_delivery_history(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(PATH, 'model', root / 'models'))
        cfg = Config(state=root / 'state', results=root / 'results')
        self.enterContext(patch.object(Config, 'load', return_value=cfg))
        base = cfg.results / 'external/models/archive/server/nn@gru@test/build20220101.000000.0'
        name = 'metadata/model_manifest.json'
        path = base / name
        atomic_json(path, {'n1': {'effective': {'a': 2}}, 'n2': {'effective': {'a': 2}}})
        checksum = ModelManifest.read(path).artifact_digest()
        row = {'path': name, 'sha256': digest(path), 'size': path.stat().st_size,
               'package': 'sent', 'sequence': 7, 'run': 'old', 'stamp': 'original', 'kind': 'reports'}
        index = {'build': {'name': base.name, 'fingerprint': 'b' * 32}, 'host': 'server', 'model': 'nn@gru@test',
                 'created_at': 'original', 'status': 'failed', 'runs': {'old': {}},
                 'files': {name: row, 'results/a': {'untouched': True}}}
        atomic_json(base / INDEX, index)
        ctx = Context(root, '0.7.27', '0.7.28', root / 'log', root / 'first/backup')
        support = migration['_manifests']
        write = support.atomic_json

        def interrupt_index(target, value):
            if target == base / INDEX:
                raise InterruptedError
            write(target, value)

        atomic_json(base / PENDING, 'other-package')
        with self.assertRaisesRegex(ValueError, 'pending artifact delivery'):
            support.apply(ctx)
        self.assertEqual(json.loads((base / PENDING).read_bytes()), 'other-package')
        (base / PENDING).unlink()
        atomic_json(base / INDEX, index | {'files': {name: row | {'sha256': 'incorrect'}}})
        with self.assertRaisesRegex(ValueError, 'differs from build index'):
            support.apply(ctx)
        self.assertEqual(digest(path), row['sha256'])
        atomic_json(base / INDEX, index)
        with patch.object(support, 'atomic_json', side_effect=interrupt_index), self.assertRaises(InterruptedError):
            support.apply(ctx)
        self.assertTrue((base / PENDING).exists())
        self.assertNotEqual(digest(path), row['sha256'])
        self.assertEqual(json.loads((base / INDEX).read_bytes()), index)
        retry = Context(root, '0.7.27', '0.7.28', root / 'retry.log', root / 'retry/backup')
        migration['apply'](retry)
        self.assertTrue(migration['verify'](retry))
        self.assertFalse((base / PENDING).exists())
        self.assertEqual(ModelManifest.read(path).artifact_digest(), checksum)
        self.assertEqual(len(ModelManifest.read(path).configs), 1)
        expected = index | {'files': index['files'] | {name: row | {'sha256': digest(path), 'size': path.stat().st_size}}}
        self.assertEqual(json.loads((base / INDEX).read_bytes()), expected)
        migration['apply'](retry)
        self.assertEqual(json.loads((base / INDEX).read_bytes()), expected)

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
