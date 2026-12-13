from dataclasses import replace
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.api.learndl_monitor.artifact_library import Library
from src.automation.artifact_exchange.core import ArtifactSpec, Config, atomic_json, publish_artifacts, receive
from src.automation.artifact_exchange.model_builds import archived_builds, load, INDEX, PENDING
from src.res.model.runtime.model_identity import build_identity

MODEL = 'nn@gru@build-test'


class ModelBuildTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.enterContext(patch('src.automation.artifact_exchange.core.ROOT', self.root))
        share = self.root / 'share'
        (share / '.stfolder').mkdir(parents=True)
        self.pub = Config(True, 'publisher', share, self.root / 'pub', self.root / 'pub-results', source_host='server')
        self.rec = Config(True, 'receiver', share, self.root / 'rec', self.root / 'rec-results', source_host='client')
        self.base = self.root / 'models/nn/gru@build-test'
        (self.base / 'results').mkdir(parents=True)
        (self.base / 'logs').mkdir()

    def publish(self, run, paths, build=None, *, adopt=False):
        specs = [ArtifactSpec(self.base / path, category='model_training', experiment=MODEL,
                              destination=str(Path(path).parent)) for path in paths]
        result, = publish_artifacts('model_training', run, specs, config=self.pub, build=build, adopt_legacy=adopt)
        return result

    def transfer(self, record):
        return self.pub.inbox / record['route'] / record['filename']

    def test_model_package_contains_final_lifecycle_acceptance_under_original_run(self):
        from src.automation.artifact_exchange import research
        from src.proj import PATH
        from src.res.model.runtime.core import ModelPath

        with (patch.object(PATH, 'lc_machine', self.root / 'machine'),
              patch.object(PATH, 'model_nn', self.root / 'models/nn'),
              patch.object(research.Config, 'load', return_value=self.pub)):
            base = ModelPath(MODEL)
            build = build_identity(self.base)
            trainer = SimpleNamespace(config=SimpleNamespace(base_path=base), callback=SimpleNamespace(callbacks=[]),
                                      training_run=SimpleNamespace(run_id='repair-run'))
            with research.final_model_delivery():
                with research.model_run(trainer):
                    (self.base / 'logs/test.md').write_text('completed testing')
                self.assertEqual(receive(self.rec), [])
                (self.base / 'metadata/evaluation_manifest.json').write_text('{"status":"passed"}')
                atomic_json(self.base / 'metadata/hidden_sources.json',
                            {'version': 1, 'build': build['fingerprint'], 'inputs': []})
                atomic_json(self.base / 'metadata/model_retirement.json',
                            {'build': build['fingerprint'], 'reason': 'test fixture'})
            self.assertEqual(receive(self.rec)[0]['status'], 'received')
            archive, index = next(archived_builds(self.rec))
            self.assertEqual(index['build']['fingerprint'], build['fingerprint'])
            self.assertIn('repair-run', index['runs'])
            self.assertEqual((archive / 'metadata/evaluation_manifest.json').read_text(), '{"status":"passed"}')
            for filename in ('hidden_sources.json', 'model_retirement.json'):
                member = f'metadata/{filename}'
                self.assertEqual((archive / member).read_bytes(), (self.base / member).read_bytes())
                self.assertIn(member, index['files'])

    def test_reconcile_missing_archive_member_even_when_publisher_has_digest(self):
        from src.automation.artifact_exchange import model_reconcile
        from src.proj import PATH

        logs = self.base / 'logs'
        (logs / 'test.md').write_text('original test output')
        (logs / 'train.md').write_text('unchanged training output')
        with patch.object(PATH, 'lc_machine', self.root / 'machine'):
            build = build_identity(self.base)
        self.publish('initial', ['logs/train.md', 'logs/test.md'], build)
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        archive, _ = next(archived_builds(self.rec))
        (archive / 'logs/test.md').unlink()
        before = model_reconcile.inventory(self.rec, 'server')
        with (patch.object(PATH, 'model', self.root / 'models'),
              patch.object(PATH, 'model_nn', self.root / 'models/nn')):
            state = self.root / 'repair'
            report = model_reconcile.publish(self.pub, before, state)
            self.assertEqual(model_reconcile.publish(self.pub, before, state), report)
            self.assertEqual(receive(self.rec)[0]['status'], 'received')
            self.assertEqual(model_reconcile.verify(self.rec, report), [])
            receipt, = report['outcomes'][0]['records']
            paths = {item['path'] for item in receipt['manifest']['files']}
            self.assertIn('logs/test.md', paths)
            self.assertNotIn('logs/train.md', paths)
            fresh = model_reconcile.inventory(self.rec, 'server')
            repeated = model_reconcile.publish(self.pub, fresh, self.root / 'repair-again')
            self.assertEqual(repeated['outcomes'][0]['records'][0]['reason'], 'model files unchanged')
        index = load(archive / INDEX)
        assert index is not None
        self.assertEqual(set(index['runs']), {'initial'})

    def test_backfill_resumes_by_fingerprint_after_source_moves_to_archive(self):
        from src.automation.artifact_exchange import model_reconcile
        from src.proj import PATH

        models = self.root / 'models'
        archived = models / 'archive' / f'{MODEL}.20261210080000'
        state = self.root / 'backfill'
        observed = {'host': 'server', 'builds': {}}
        (self.base / 'logs/test.md').write_text('saved evaluation')
        with (patch.object(PATH, 'model', models), patch.object(PATH, 'model_nn', models / 'nn'),
              patch.object(PATH, 'lc_machine', self.root / 'machine')):
            build = build_identity(self.base)
            with self.assertRaisesRegex(InterruptedError, 'checkpoint'):
                def pause(**_):
                    raise InterruptedError('checkpoint')

                model_reconcile.publish(self.pub, observed, state, checkpoint=pause)
            archived.parent.mkdir()
            self.base.rename(archived)
            report = model_reconcile.publish(self.pub, observed, state)
        self.assertFalse(self.base.exists())
        self.assertEqual(report['outcomes'][0]['fingerprint'], build['fingerprint'])
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        received, index = next(archived_builds(self.rec))
        self.assertEqual(index['status'], 'unknown')
        self.assertEqual(index['runs'], {})
        self.assertEqual(model_reconcile.verify(self.rec, report), [])
        member = index['files'].pop('logs/test.md')
        atomic_json(received / INDEX, index)
        self.assertTrue((received / 'logs/test.md').is_file())
        self.assertRegex(model_reconcile.verify(self.rec, report)[0], 'logs/test.md.*not indexed')
        index['files']['logs/test.md'] = member | {'sequence': 0}
        atomic_json(received / INDEX, index)
        self.assertTrue(model_reconcile.verify(self.rec, report))

        archived.rename(self.base)
        (self.base / 'logs/test.md').write_text('new evaluation')
        self.publish('later', ['logs/test.md'], build)
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        self.assertEqual(model_reconcile.verify(self.rec, report), [])
        _, updated = next(archived_builds(self.rec))
        self.assertEqual(updated['status'], 'success')
        self.assertEqual(set(updated['runs']), {'later'})

    def test_html_captures_identify_each_training_segment_in_one_delivery(self):
        from src.proj import PATH

        first, resumed, older = ('a' * 32, 'b' * 32, 'c' * 32)
        with patch.object(PATH, 'lc_machine', self.root / 'machine'):
            build = build_identity(self.base)
        logs = self.base / 'logs'
        (logs / 'html').mkdir()
        (logs / 'train.md').write_text(
            f"## 2026-11-30T13:00:00+00:00 · schedule · {build['name']} · {first}\n"
            "- train failed (TrainingPaused): Paused\n"
            f"## 2026-12-01T13:00:00+00:00 · schedule · {build['name']} · {resumed}\n"
            "- In Stage [fit], resuming 4 models, 1 to go!\n"
            "- train completed\n")
        (logs / 'test.md').write_text(
            f"## 2026-12-01T14:00:00+00:00 · schedule · {build['name']} · {resumed}\n"
            "- test completed\n")
        captures = [f'logs/html/{run}.html' for run in (first, resumed, older)]
        for name in captures:
            (self.base / name).write_text('<title>Scheduled &amp; archived run</title>')
        self.publish(resumed, ['logs/train.md', 'logs/test.md', *captures], build)
        self.assertEqual(receive(self.rec)[0]['status'], 'received')

        library = Library('model_preview', self.rec, self.root / 'monitor')
        with patch('src.res.model.runtime.core.model_path.source_models', return_value=[]):
            files = library.model_listing()['files']
            labels = {row['run']: row['html_log'] for row in files if 'html_log' in row}
            self.assertEqual(labels[first], {'training': True, 'resume': False, 'testing': False,
                                            'segment': 1, 'started_at': '2026-11-30T13:00:00+00:00',
                                            'status': 'paused'})
            self.assertEqual(labels[resumed], {'training': True, 'resume': True, 'testing': True,
                                              'segment': 2, 'started_at': '2026-12-01T13:00:00+00:00',
                                              'status': 'completed'})
            self.assertEqual(labels[older], {'title': 'Scheduled & archived run', 'short_id': older[:8]})
            self.assertEqual({row['label'] for row in library.listing(first)}, {first + '.html', 'train.md'})
            self.assertEqual({row['label'] for row in library.listing(resumed)},
                             {resumed + '.html', 'train.md', 'test.md'})

    def test_model_preview_moves_only_selected_build_and_routes_new_deliveries(self):
        from src.res.model.workflow.model_management import inventory, manage
        from src.proj import PATH

        self.enterContext(patch.object(PATH, 'lc_machine', self.root / 'machine'))
        self.enterContext(patch('src.res.model.runtime.core.model_path.source_models', return_value=[]))
        original = build_identity(self.base, fresh=True)
        report = self.base / 'results/report.txt'
        report.write_text('initial')
        events = self.base / 'events'
        events.mkdir()
        (events / 'events.out.tfevents.test').write_bytes(b'events')
        db = self.base / 'study.sqlite3'
        with sqlite3.connect(db) as connection:
            connection.execute('CREATE TABLE sample (x integer)')
        publish_artifacts('model_training', 'original', [
            ArtifactSpec(path, kind=kind, category='model_training', experiment=MODEL)
            for path, kind in ((report, 'reports'), (events, 'tensorboard'), (db, 'optuna'))
        ], config=self.pub, build=original)
        self.assertEqual(receive(self.rec)[0]['status'], 'received')

        library = Library('model_preview', self.rec, self.root / 'monitor')
        self.enterContext(patch('src.api.learndl_monitor.experiments.Instances.discover', return_value=[]))

        def execute(action, build, value=None):
            entry = next(row for row in inventory(library.management_context()).values() if row['build'] == build['name'])
            item = dict(id=entry['id'], value=value)
            planned, = manage(library.management_context(), action, [item])
            self.assertTrue(planned.get('ok'), planned)
            applied, = manage(library.management_context(), action, [item | {'target': planned['target']}], apply=True)
            self.assertTrue(applied.get('ok'), applied)
            return Path(applied['target'])

        entry, = inventory(library.management_context()).values()
        atomic_json(library.state / 'model_views.json', {entry['model_id']: {entry['build']: 'archived_trash'}})
        self.assertTrue(next(iter(inventory(library.management_context()).values()))['hidden'])
        execute('archive', original)
        archived = execute('rename', original, 'renamed')
        self.assertEqual(archived.relative_to(self.rec.results).parts,
                         ('external', 'models', 'archive', 'server', 'nn@gru@renamed', original['name']))
        report.write_text('update')
        updated = self.publish('update', ['results/report.txt'], original)
        self.assertEqual(receive(self.rec)[0]['target'], str(archived))
        self.assertEqual((archived / 'results/report.txt').read_text(), 'update')
        receipt = load(self.rec.state / 'received' / (updated['manifest']['id'] + '.json'), {})
        self.assertEqual(receipt['target'], str(archived))
        self.assertTrue(next(iter(inventory(library.management_context()).values()))['hidden'])

        self.base.rename(self.root / 'original')
        report.parent.mkdir(parents=True)
        report.write_text('new build')
        newer = build_identity(self.base, fresh=True)
        self.publish('newer', ['results/report.txt'], newer)
        result, = receive(self.rec)
        self.assertEqual(Path(result['target']).parent.name, MODEL)
        self.assertNotEqual(Path(result['target']).parent, archived.parent)
        self.assertEqual({(row['name'], row['hidden']) for row in inventory(library.management_context()).values()},
                         {('nn@gru@renamed', True), (MODEL, False)})
        execute('show', original)
        restored = execute('restore_archive', original)
        numbered = execute('renumber', original, '2')
        self.assertFalse(restored.exists())
        self.assertEqual(numbered.parent.name, 'nn@gru@renamed@2')
        self.assertEqual((numbered / 'results/report.txt').read_text(), 'update')
        self.assertEqual(report.read_text(), 'new build')

        from src.api.learndl_monitor.experiments import synced_sources

        for rows in synced_sources(self.rec.results).values():
            source, = rows
            self.assertTrue(Path(source['path']).is_relative_to(numbered))
        other = replace(self.pub, source_host='another-server')
        publish_artifacts('model_training', 'other-host', [
            ArtifactSpec(report, category='model_training', experiment=MODEL)
        ], config=other, build=original)
        received, = receive(self.rec)
        self.assertEqual(Path(received['target']).parent.parent.name, 'another-server')
        self.assertEqual((numbered / 'results/report.txt').read_text(), 'update')
        # Report-only packages still carry the source build's creation date in the index.
        catalog = library.model_listing()['models']
        dates = {(build['host'], build['build']): build['created_at']
                 for model in catalog.values() for build in model['builds']}
        self.assertEqual(dates, {
            ('server', original['name']): original['created_at'],
            ('server', newer['name']): newer['created_at'],
            ('another-server', original['name']): original['created_at'],
        })

    def test_manage_local_empty_directory_and_restore_with_number_conflict(self):
        from src.res.model.workflow.model_management import inventory, manage
        from src.proj import PATH

        base = self.root / 'models'
        archive = base / 'archive'
        archive.mkdir()
        self.enterContext(patch.object(PATH, 'model', base))
        self.enterContext(patch.object(PATH, 'model_nn', base / 'nn'))
        self.enterContext(patch.object(PATH, 'model_archive', archive))
        self.enterContext(patch('src.res.model.runtime.core.model_path.ModelPath.log_file'))
        self.enterContext(patch('src.api.learndl_monitor.experiments.Instances.discover', return_value=[]))
        library = Library('model_preview', self.rec, self.root / 'monitor')

        def plan(operation, entry, value=None):
            result, = manage(library.management_context(), operation, [dict(id=entry['id'], value=value)])
            self.assertTrue(result.get('ok'), result)
            return result

        def apply(operation, planned, value=None):
            result, = manage(library.management_context(), operation, [planned | {'value': value}], apply=True)
            self.assertTrue(result.get('ok'), result)
            return Path(result['target'])

        entry, = inventory(library.management_context()).values()
        self.assertEqual(library.model_listing()['files'], [])
        import portalocker

        marker = self.base / '.lifecycle.lock'
        with portalocker.Lock(str(marker), timeout=0):
            blocked, = manage(library.management_context(), 'archive', [{'id': entry['id']}])
            self.assertIn('error', blocked)
            self.assertTrue(self.base.is_dir())
        marker.unlink()
        planned = plan('archive', entry)
        self.assertTrue(self.base.is_dir())
        self.assertFalse((self.base / '.lifecycle.lock').exists())
        self.assertFalse((library.state / 'model_history.json').exists())
        self.assertFalse((library.state / 'model_move.json').exists())
        moved = apply('archive', planned)
        self.assertEqual(moved.parent, archive)
        from src.res.model.workflow.model_management import undo_latest
        context = library.management_context()
        self.assertTrue(undo_latest(context)['ok'])

        def fail_history(path, value):
            if path.name == 'model_history.json':
                raise OSError('interrupted history update')
            atomic_json(path, value)

        with patch('src.res.model.workflow.model_management.operations.atomic_json', side_effect=fail_history):
            with self.assertRaisesRegex(OSError, 'interrupted history'):
                undo_latest(context, apply=True)
        self.assertTrue(undo_latest(context)['ok'])
        self.assertTrue(undo_latest(context, apply=True)['ok'])
        self.assertFalse((library.state / 'undo_move.json').exists())
        entry, = inventory(context).values()
        moved = apply('archive', plan('archive', entry))
        self.base.mkdir()
        archived = next(row for row in inventory(library.management_context()).values() if row['archived'])
        restore = plan('restore_archive', archived)
        self.assertTrue(restore['name'].endswith('@2'))
        restored = apply('restore_archive', restore)
        row = next(row for row in inventory(library.management_context()).values() if row['path'] == str(restored))
        conflict, = manage(library.management_context(), 'renumber', [{'id': row['id'], 'value': '1'}])
        self.assertIn('destination already exists', conflict['error'])
        renamed = apply('rename', plan('rename', row, 'another'), 'another')
        self.assertTrue(renamed.is_dir())
        self.assertTrue(self.base.is_dir())

        from src.api.calls.files import _manage_model_paths
        from src.res.model.workflow.model_management import operation_history
        with patch('src.api.learndl_monitor.artifact_library.Library', return_value=library), \
                patch('builtins.input', return_value='y'), patch('src.api.calls.files.Logger.stdout_pairs'):
            _manage_model_paths([renamed], 'rename', 'via_cli')
        self.assertFalse(renamed.exists())
        last = operation_history(library.management_context())[-1]
        self.assertEqual(last['entry'], 'cli')
        self.assertTrue(Path(last['changes'][0]['target']).is_dir())

    def test_old_property_packet_after_new_layout_uses_the_same_build(self):
        from src.proj import PATH

        with patch.object(PATH, 'lc_machine', self.root / 'machine'):
            build = build_identity(self.base)
        prop = self.base / 'metadata/property.jsonl'
        old = self.base / 'logs/property.jsonl'
        old.write_bytes(prop.read_bytes())
        earlier = self.publish('old-publisher', ['logs/property.jsonl'], build)
        packet = self.transfer(earlier)
        content = packet.read_bytes()
        packet.unlink()
        prop.write_text(prop.read_text() + '{"kind":"last_test","status":"success"}\n')
        self.publish('new-publisher', ['metadata/property.jsonl'], build)
        result, = receive(self.rec)
        target = Path(result['target'])
        for _ in range(2):
            packet.parent.mkdir(parents=True, exist_ok=True)
            packet.write_bytes(content)
            outcome, = receive(self.rec)
            self.assertEqual(outcome['target'], str(target))
            self.assertEqual((target / 'metadata/property.jsonl').read_bytes(), prop.read_bytes())
            self.assertFalse((target / 'logs/property.jsonl').exists())
        self.assertEqual(len(list(archived_builds(self.rec))), 1)
        library = Library('model_preview', self.rec, self.root / 'monitor')
        with patch('src.res.model.runtime.core.model_path.source_models', return_value=[]):
            listing = library.model_listing()
            row, = [f for f in listing['files'] if f['relative'] == 'metadata/property.jsonl']
            self.assertIn('read-only', library.manage('delete', [row['id']])[0]['error'])

    def test_archived_legacy_build_adoption_keeps_location_and_hidden_state(self):
        from src.res.model.workflow.model_management import inventory, manage
        from src.proj import PATH

        self.enterContext(patch.object(PATH, 'lc_machine', self.root / 'machine'))
        self.enterContext(patch('src.res.model.runtime.core.model_path.source_models', return_value=[]))
        self.enterContext(patch('src.api.learndl_monitor.experiments.Instances.discover', return_value=[]))
        atomic_json(self.rec.state / 'model_builds_ready.json', {})
        (self.base / 'results/report.txt').write_text('legacy')
        self.publish('legacy', ['results/report.txt'])
        self.assertEqual(receive(self.rec)[0]['status'], 'received')

        library = Library('model_preview', self.rec, self.root / '.local_resources/learndl_monitor')
        entry, = inventory(library.management_context()).values()
        selection = {'id': entry['id']}
        manage(library.management_context(), 'hide', [selection | {'target': entry['path']}], apply=True)
        planned, = manage(library.management_context(), 'archive', [selection])
        with patch('src.res.model.workflow.model_management.operations.update_state', side_effect=OSError('interrupted')):
            outcome, = manage(library.management_context(), 'archive', [planned], apply=True)
            self.assertEqual(outcome['error'], 'interrupted')
        self.assertEqual(manage(library.management_context(), 'recover', [], apply=True), [{'ok': True}])
        archived = Path(planned['target'])
        self.assertTrue(archived.is_dir())

        formal = build_identity(self.base)
        self.publish('adopt', ['metadata/property.jsonl'], formal, adopt=True)
        outcome, = receive(self.rec)
        self.assertEqual(outcome['status'], 'received', outcome)
        target = archived.with_name(formal['name'])
        self.assertEqual(outcome['target'], str(target))
        self.assertEqual((target / 'results/report.txt').read_text(), 'legacy')
        self.assertTrue(next(iter(inventory(library.management_context()).values()))['hidden'])

    def test_history_undo_retains_updates_and_restores_visibility(self):
        from src.res.model.workflow.model_management import inventory, manage, operation_history, undo_latest
        from src.proj import PATH
        self.enterContext(patch.object(PATH, 'lc_machine', self.root / 'machine'))
        self.enterContext(patch('src.res.model.runtime.core.model_path.source_models', return_value=[]))
        self.enterContext(patch('src.api.learndl_monitor.experiments.Instances.discover', return_value=[]))
        build = build_identity(self.base, fresh=True)
        report = self.base / 'results/report.txt'
        report.write_text('before')
        self.publish('before', ['results/report.txt'], build)
        receive(self.rec)
        library = Library('model_preview', self.rec, self.root / 'monitor')
        original, = inventory(library.management_context()).values()
        for action, value in [('rename', 'new-name@2'), ('archive', None), ('hide', None)]:
            row, = inventory(library.management_context()).values()
            item = dict(id=row['id'], value=value)
            planned, = manage(library.management_context(), action, [item])
            self.assertTrue(planned.get('ok'), planned)
            result, = manage(library.management_context(), action, [item | {'target': planned['target']}], apply=True,
                             entry='cli' if action == 'archive' else 'web')
            self.assertTrue(result.get('ok'), result)
        report.write_text('updated')
        self.publish('updated', ['results/report.txt'], build)
        receive(self.rec)
        self.assertEqual(len(operation_history(library.management_context())), 3)
        for _ in range(3):
            self.assertTrue(undo_latest(library.management_context())['ok'])
            self.assertTrue(undo_latest(library.management_context(), apply=True)['ok'])
        row, = inventory(library.management_context()).values()
        self.assertEqual(row['path'], original['path'])
        self.assertFalse(row['hidden'])
        self.assertEqual((Path(row['path']) / 'results/report.txt').read_text(), 'updated')
        self.assertTrue(all(batch['undone'] for batch in operation_history(library.management_context())))

    def test_two_restarts_and_two_retests_keep_one_build_including_replayed_updates(self):
        from src.proj import PATH

        with patch.object(PATH, 'lc_machine', self.root / 'machine'):
            build = build_identity(self.base, fresh=True)
        summary = self.base / 'results/summary.txt'
        summary.write_text('initial')
        unchanged = self.base / 'results/initial.txt'
        unchanged.write_text('only in the first update')
        first = self.publish('initial', ['results/summary.txt', 'results/initial.txt'], build)
        delayed = self.root / first['filename']
        self.transfer(first).rename(delayed)
        for run, phase in [('resume-fit-1', 'train'), ('resume-fit-2', 'train'),
                           ('resume-test-1', 'test'), ('resume-test-2', 'test')]:
            summary.write_text(run)
            log = self.base / 'logs' / (phase + '.md')
            with log.open('a') as stream:
                stream.write(f'## {phase} · {run}\n\n- completed\n')
            record = self.publish(run, ['results/summary.txt', 'results/initial.txt', f'logs/{phase}.md'], build)
            self.assertEqual(record['status'], 'published', record)
            self.assertNotIn('results/initial.txt', {f['path'] for f in record['manifest']['files']})
        self.assertEqual(len(receive(self.rec)), 4)
        self.transfer(first).parent.mkdir(parents=True)
        delayed.rename(self.transfer(first))
        packet = self.transfer(first).read_bytes()
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        self.transfer(first).parent.mkdir(parents=True)
        self.transfer(first).write_bytes(packet)
        self.assertEqual(receive(self.rec)[0]['status'], 'received')

        (target, index), = archived_builds(self.rec)
        self.assertEqual(target.name, build['name'])
        self.assertEqual(len(index['runs']), 5)
        self.assertEqual((target / 'results/summary.txt').read_text(), 'resume-test-2')
        self.assertEqual((target / 'results/initial.txt').read_text(), 'only in the first update')
        self.assertEqual((target / 'logs/test.md').read_text().count('## '), 2)

        library = Library('model_preview', self.rec, self.root / 'monitor')
        with patch('src.res.model.runtime.core.model_path.source_models', return_value=[]):
            initial = library.listing('initial')
            self.assertEqual([(row['relative'], row['run']) for row in initial], [('results/initial.txt', 'initial')])
            resumed = {row['relative'] for row in library.listing('resume-test-1')}
            self.assertEqual(resumed, {'logs/test.md'})

    def test_migrated_trash_restores_after_build_adoption_and_replay(self):
        from src.automation.version_patch import load_patch_support
        from src.proj import PATH

        self.enterContext(patch('src.res.model.runtime.core.model_path.source_models', return_value=[]))
        library = Library('model_preview', self.rec, self.root / '.local_resources/learndl_monitor')
        source = self.base / 'results/report.txt'
        source.write_text('legacy')
        record = self.publish('old', ['results/report.txt'])
        packet = self.transfer(record).read_bytes()
        old = Path(receive(self.rec)[0]['target'])
        migration = load_patch_support('0.7.7', 'model_builds')
        old_file = old / 'results/report.txt'
        old_file.write_text('modified')
        with self.assertRaisesRegex(ValueError, 'differs from its manifest'):
            migration.migrate_receiver(self.rec, self.root, self.root / 'backup')
        self.assertTrue(old_file.is_file())
        old_file.write_text('legacy')
        original, = library.listing()
        self.assertTrue(library.manage('delete', [original['id']])[0]['ok'])
        migration.migrate_receiver(self.rec, self.root, self.root / 'backup')
        atomic_json(self.rec.state / 'model_builds_ready.json', {})
        with patch.object(PATH, 'lc_machine', self.root / 'machine'):
            build = build_identity(self.base)
        self.publish('adopt', ['metadata/property.jsonl'], build, adopt=True)
        target = Path(receive(self.rec)[0]['target'])
        self.transfer(record).parent.mkdir(parents=True, exist_ok=True)
        self.transfer(record).write_bytes(packet)
        self.assertEqual(receive(self.rec)[0]['target'], str(target))
        trashed, = [row for row in library.listing() if row.get('trashed')]
        self.assertTrue(library.manage('restore', [trashed['id']])[0]['ok'])
        restored, = [row for row in library.listing() if row['label'] == 'report.txt']
        self.assertEqual((target / restored['relative']).read_text(), 'legacy')
        self.assertEqual(restored['run'], 'old')

    def test_old_packets_attach_to_history_and_rebuild_stays_separate(self):
        from src.proj import PATH

        atomic_json(self.rec.state / 'model_builds_ready.json', {})
        summary = self.base / 'results/summary.txt'
        summary.write_text('old')
        self.publish('legacy', ['results/summary.txt'])
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        with patch.object(PATH, 'lc_machine', self.root / 'machine'):
            first = build_identity(self.base)
            props = 'metadata/property.jsonl'
            summary.write_text('new')
            outcome = self.publish('adopt', ['results/summary.txt', props], first, adopt=True)
            self.assertEqual(outcome['status'], 'published', outcome)
            self.assertEqual(receive(self.rec)[0]['status'], 'received')
            self.assertEqual(build_identity(self.base), first)
            original = self.base / props
            original.unlink()
            second = build_identity(self.base)
        self.assertNotEqual(first['fingerprint'], second['fingerprint'])
        prefix, _, suffix = first['name'].rpartition('.')
        self.assertEqual(second['name'], prefix + '.' + str(int(suffix) + 1))
        summary.write_text('retrained')
        self.publish('retrained', ['results/summary.txt', props], second)
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        rows = dict((folder.name, index) for folder, index in archived_builds(self.rec))
        self.assertEqual(set(rows), {first['name'], second['name']})
        self.assertIn('legacy', rows[first['name']]['runs'])
        library = Library('model_preview', self.rec, self.root / 'monitor')
        with patch('src.res.model.runtime.core.model_path.source_models', return_value=[]):
            model, = library.model_listing()['models'].values()
            self.assertEqual(len(model['builds']), 2)
            self.assertEqual(library.model_folder(model['id'], first['name']).name, first['name'])

    def test_interrupted_file_replacement_retries_before_older_packet(self):
        from src.proj import PATH

        with patch.object(PATH, 'lc_machine', self.root / 'machine'):
            build = build_identity(self.base)
        summary = self.base / 'results/summary.txt'
        summary.write_text('first')
        first = self.publish('first', ['results/summary.txt'], build)
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        summary.write_text('second')
        second = self.publish('second', ['results/summary.txt'], build)
        target = self.rec.results / 'external/models/server' / MODEL / build['name']
        with patch('src.automation.artifact_exchange.model_builds.replace_file', side_effect=OSError('interrupted')):
            self.assertEqual(receive(self.rec)[0]['status'], 'failed')
        self.assertEqual(load(target / PENDING), second['id'])
        committed = load(target / INDEX)
        assert committed is not None
        self.assertEqual(committed['files']['results/summary.txt']['package'], first['id'])
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        self.assertEqual((target / 'results/summary.txt').read_text(), 'second')

    def test_original_results_and_status_log_survive_explicit_reset(self):
        from src.proj import PATH
        from src.res.model.runtime.core import ModelPath

        short_root = self.root / 'models/st'
        archive = self.root / 'models/archive'
        with patch.object(PATH, 'lc_machine', self.root / 'machine'), \
                patch.object(PATH, 'model_st', short_root), patch.object(PATH, 'model_archive', archive), \
                patch.object(ModelPath, 'log_operation'):
            model = ModelPath('st@' + MODEL)
            model.mkdir(exist_ok=True)
            before = build_identity(model.base)
            model('logs').mkdir(exist_ok=True)
            model('logs', 'train.md').write_text('original training log')
            model.rslt('summary.txt').write_text('original report')
            model.clear_model_path()
            model.mkdir(exist_ok=True)
            after = build_identity(model.base, reset=True)
            preserved, = archive.iterdir()
            self.assertEqual(build_identity(preserved), before)
            self.assertNotEqual(before['fingerprint'], after['fingerprint'])
            self.assertFalse(model('logs', 'train.md').exists())
            self.assertEqual((preserved / 'logs/train.md').read_text(), 'original training log')
            self.assertEqual((preserved / 'results/summary.txt').read_text(), 'original report')
            self.assertIsNone(ModelPath.resume_from_archive(model.full_name))
