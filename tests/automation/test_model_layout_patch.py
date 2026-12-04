"""Exercise v0.7.23 model migration and replay with isolated source and receiver builds."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.automation.artifact_exchange.core import Config, digest
from src.automation.artifact_exchange.model_builds import ALIAS, INDEX, adopt_history, apply_update, validate_model_members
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

    def _deliver(self, base, sequence, contents, *, legacy=False):
        staging = self.root / 'incoming'
        files = []
        for name, value in contents.items():
            src = staging / name
            src.parent.mkdir(parents=True, exist_ok=True)
            src.write_text(value)
            files.append(dict(path=name, size=src.stat().st_size, sha256=digest(src)))
        packet = dict(id=str(sequence), run_id=str(sequence), host='host', task='model', files=files,
                      build_sequence=sequence, model_build=self.build)
        validate_model_members(packet)
        apply_update(base, staging, packet, {n: Path(n) for n in contents}, {}, legacy=legacy, normalize=True)
        return json.loads((base / INDEX).read_text())

    def test_conflicting_capture_paths_survive_order_retry_and_late_packets(self):
        old, new = 'html/capture.html', 'logs/html/capture.html'
        for order in ((old, new), (new, old)):
            with self.subTest(order=order):
                target = self.root / order[0].split('/')[0] / self.build['name']
                packet = {name: name for name in order}
                for sequence, contents in [(4, packet), (4, packet), (5, {old: 'updated'}), (3, {old: 'late'})]:
                    index = self._deliver(target, sequence, contents)
                    saved = index['layout_aliases'][old]
                    self.assertEqual((target / saved).read_text(), old if sequence == 4 else 'updated')
                    self.assertEqual((target / new).read_text(), new)
                    self.assertEqual(set(index['files']), {new, saved})

    def test_migrated_legacy_only_capture_keeps_its_own_sequence(self):
        base = self.config.results / 'external/models/host/model' / self.build['name']
        old, new = 'html/session.html', 'logs/html/session.html'
        (base / old).parent.mkdir(parents=True)
        (base / old).write_text('legacy')
        row = dict(path=old, sha256=digest(base / old), sequence=5, stamp='5', run='5', package='5',
                   kind='reports', size=(base / old).stat().st_size)
        atomic_json(base / INDEX, dict(host='host', model='model', created_at='5', build=self.build,
                                      files={old: row}, runs={}))
        migration.apply(self.ctx)
        self.assertTrue(migration.verify(self.ctx))
        index = self._deliver(base, 3, {new: 'late canonical', old: 'stale legacy'})
        self.assertEqual((base / new).read_text(), 'late canonical')
        self.assertEqual((base / index['layout_aliases'][old]).read_text(), 'legacy')

    def test_existing_direct_alias_survives_interrupted_canonical_update(self):
        base = self.root / self.build['name']
        old, new = 'html/session.html', 'logs/html/session.html'
        index = self._deliver(base, 1, {new: 'before'})
        atomic_json(base / INDEX, index | {'layout_aliases': {old: new}})
        from src.automation.artifact_exchange import model_builds
        replace_file = model_builds.replace_file

        def interrupt(source, destination):
            if destination == base / new:
                raise OSError('interrupted')
            replace_file(source, destination)

        packet = {old: 'revised historical', new: 'after'}
        with patch.object(model_builds, 'replace_file', side_effect=interrupt), self.assertRaises(OSError):
            self._deliver(base, 2, packet)
        retried = self._deliver(base, 2, packet)
        self.assertEqual((base / retried['layout_aliases'][old]).read_text(), 'revised historical')
        self.assertEqual((base / new).read_text(), 'after')

    def test_adoption_keeps_capture_aliases_and_rejects_conflicting_routes(self):
        root = self.config.results / 'external/models/host/model'
        history, target = root / 'build-legacy', root / self.build['name']
        old, new = 'html/session.html', 'logs/html/session.html'
        historical = self._deliver(history, 1, {old: 'old', new: 'current'}, legacy=True)
        saved = historical['layout_aliases'][old]
        formal = self._deliver(target, 2, {new: 'formal'})
        atomic_json(root / ALIAS, history.name)
        manifest = dict(model_build=self.build, adopt_legacy=True, host='host', task='model')
        atomic_json(target / INDEX, formal | {'layout_aliases': {old: new}})
        with self.assertRaisesRegex(ValueError, 'Conflicting model capture alias'):
            adopt_history(target, manifest, self.config, self.root / 'monitor')
        self.assertTrue((history / INDEX).exists())
        atomic_json(target / INDEX, formal)
        adopt_history(target, manifest, self.config, self.root / 'monitor')
        self.assertEqual(json.loads((target / INDEX).read_text())['layout_aliases'][old], saved)
        self._deliver(target, 3, {old: 'late delivery'})
        self.assertEqual((target / saved).read_text(), 'late delivery')
        self.assertEqual((target / new).read_text(), 'formal')

    def test_script_preview_resolves_legacy_migrated_and_new_captures(self):
        from src.api.interactive.util.components.script import conditional_path
        from src.api.util.backend.script import ScriptHeader

        header = ScriptHeader.read_from_file(PATH.main / 'scripts/5_test/0_test_model.py')
        template = header.file_previewer['path']
        params = {'model_name': 'nn/gru@test'}
        base = self.models / params['model_name']
        old = base / 'results/training_output.html'
        old.parent.mkdir(parents=True)
        old.write_text('<title>run</title><div class="add-infos">')
        self.assertEqual(conditional_path(template, params), str(old))
        migration.apply(self.ctx)
        self.assertTrue(migration.verify(self.ctx))
        migrated = base / 'logs/html/training_output.html'
        self.assertEqual(conditional_path(template, params), str(migrated))
        capture = migrated.with_name('f' * 32 + '.html')
        capture.write_text('new run')
        os.utime(migrated, (1, 1))
        self.assertEqual(conditional_path(template, params), str(capture))
        self.assertEqual(conditional_path(template, {'model_name': 'nn/missing'}), '')
        self.assertEqual(conditional_path(template, {'model_name': '../outside'}), '')

    def test_conflicting_identity_aborts_preflight(self):
        model = self.models / 'factor/value'
        atomic_json(model / 'logs/property.jsonl', {'build': 'one'})
        atomic_json(model / 'metadata/property.jsonl', {'build': 'two'})
        with self.assertRaisesRegex(ValueError, 'Conflicting model metadata'):
            migration.apply(self.ctx)
        self.assertTrue((model / 'logs/property.jsonl').is_file())
        self.assertFalse((self.config.state / migration.JOURNAL).exists())
