"""Exercise authenticated model tickets across two isolated artifact roots."""
from __future__ import annotations

import json
from zipfile import ZipFile
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.ops.artifact_exchange.core import ArtifactSpec, Config, publish_artifacts, receive
from src.ops.artifact_exchange.model_builds import archived_builds
from src.res.model.workflow.model_management import ModelManagementContext, inventory, manage
from src.res.model.workflow.model_management.ticket_status import TicketPeer
from src.res.model.workflow.model_management.tickets import TicketStore, service_tick
from src.shared.file_ops import atomic_json


class ModelTicketsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.publisher = self.config('server', 'publisher')
        self.receiver = self.config('client', 'receiver')
        self.context = self.context_for(self.publisher)
        self.store = TicketStore(self.receiver)
        self.server = TicketStore(self.publisher)
        from src.proj import PATH

        for key, value in {'runtime': self.root / 'runtime',
                           'model': self.context.model_root, 'model_nn': self.context.model_root / 'nn',
                           'model_archive': self.context.model_archive}.items():
            self.enterContext(patch.object(PATH, key, value))
        self.model = self.context.model_root / 'nn' / 'gru@ticket-st'
        self.name = 'nn@gru@ticket-st'
        self.build = self.model_build(self.model, 'a')
        self.publish(self.model, self.name, 'initial', self.build)
        self.sync_artifacts()
        self.worklists = self.root / 'worklists'
        self.worklists.mkdir()
        self.enterContext(patch.object(PATH, 'sched_worklists', self.worklists))

    def config(self, host, role):
        base = self.root / host
        share = base / 'share'
        (share / '.stfolder').mkdir(parents=True)
        config = Config(True, role, share, base / 'state', base / 'results', source_host=host)
        peer = config.state / 'model_ticket_peer.json'
        atomic_json(peer, {'client': 'client', 'server': 'server', 'key': '42' * 32,
                           'ssh_alias': 'ticket-ssh' if role == 'receiver' else None})
        peer.chmod(0o600)
        return config

    def context_for(self, config):
        root = config.results.parent
        return ModelManagementContext(config, root / 'monitor', root / 'models', root / 'models/archive')

    def model_build(self, path, digit):
        build = {'kind': 'build', 'name': f'build20261209.010203.{ord(digit) - 97}',
                 'fingerprint': digit * 32}
        for folder, file in [('archive', 'weights.pt'), ('snapshot', 'predictions'),
                             ('logs', 'train.md'), ('metadata', 'property.jsonl')]:
            (path / folder).mkdir(parents=True)
            (path / folder / file).write_text(json.dumps(build) + '\n' if folder == 'metadata' else digit)
        return build

    def publish(self, path, name, run, build):
        result, = publish_artifacts('model_training', run, [
            ArtifactSpec(path / 'logs/train.md', category='model_training', experiment=name, destination='logs'),
        ], config=self.publisher, build=build)
        self.assertEqual(result['status'], 'published', result)
        return result

    def sync_artifacts(self):
        shutil.copytree(self.publisher.inbox, self.receiver.inbox, dirs_exist_ok=True)
        shutil.rmtree(self.publisher.inbox)
        result = receive(self.receiver)
        self.assertTrue(result)
        self.assertTrue(all(row['status'] == 'received' for row in result), result)

    def row(self, build):
        return next(row for row in inventory(self.context_for(self.receiver)).values()
                    if row['fingerprint'] == build['fingerprint'])

    def transfer(self, directory, origin, destination):
        shutil.copytree(origin.share / directory, destination.share / directory, dirs_exist_ok=True)

    def send(self, operation, value='', snapshot=True):
        ticket = self.store.create(self.row(self.build), operation, value, snapshot)
        with patch('subprocess.run', side_effect=subprocess.TimeoutExpired('ssh', 8)):
            service_tick(self.receiver)
            self.assertFalse((self.store.share / 'requests' / (ticket['id'] + '.json')).exists())
            proof = ''
            if operation == 'retire':
                proof = '作废 ' + ticket['name']
            elif operation == 'purge':
                proof = f"删除 {ticket['name']} {ticket['fingerprint'][-8:]}"
            self.store.confirm(ticket['id'], proof)
            service_tick(self.receiver)
        self.assertEqual(self.store.list()[-1]['status'], 'queued')
        self.transfer('requests', self.store, self.server)
        service_tick(self.publisher, self.context)
        self.transfer('receipts', self.server, self.store)
        service_tick(self.receiver)
        return self.store.list()[-1]

    def queue(self, build, operation='archive'):
        ticket = self.store.create(self.row(build), operation, '', True)
        queued = self.store.confirm(ticket['id'])
        request = {key: value for key, value in queued.items() if key != 'status'}
        return TicketPeer(self.receiver).envelope('request', request)

    def deliver_receipts(self):
        self.transfer('receipts', self.server, self.store)
        with patch('subprocess.run', side_effect=subprocess.TimeoutExpired('ssh', 8)):
            service_tick(self.receiver)

    def another_build(self, name, digit):
        source = self.model.with_name('gru@' + name)
        build = self.model_build(source, digit)
        self.publish(source, 'nn@gru@' + name, name, build)
        self.sync_artifacts()
        return build

    def test_unreadable_weight_directory_preserves_original_until_retry(self):
        envelope = self.queue(self.build)
        peer = TicketPeer(self.publisher)
        self.server.receive(peer, envelope)
        scandir = os.scandir

        def unreadable(path):
            if not isinstance(path, int) and Path(path) == self.model / 'archive':
                raise OSError('Simulated unreadable weights directory')
            return scandir(path)

        with patch('os.scandir', side_effect=unreadable):
            service_tick(self.publisher, self.context)
        self.assertIsNone(self.server.receive(peer, envelope))
        self.assertEqual((self.model / 'archive/weights.pt').read_text(), 'a')
        self.assertEqual(json.loads((self.model / 'metadata/property.jsonl').read_text()), self.build)
        self.assertFalse(list(self.context.model_archive.rglob('*.zip')))
        self.assertFalse(list(self.context.model_archive.rglob('*.partial')))
        service_tick(self.publisher, self.context)
        self.deliver_receipts()
        self.assertEqual(self.send('restore_archive')['status'], 'succeeded')
        self.assertEqual((self.model / 'archive/weights.pt').read_text(), 'a')

    def test_archive_commit_resumes_from_staged_original_after_same_name_rebuild(self):
        request = self.queue(self.build)
        peer = TicketPeer(self.publisher)
        self.server.receive(peer, request)
        record = self.server.state / 'builds' / (self.build['fingerprint'] + '.json')

        def interrupt(path, data):
            if path == record:
                raise OSError('Interrupted after staging the original')
            atomic_json(path, data)

        with patch('src.res.model.workflow.model_management.server_operations.atomic_json', side_effect=interrupt):
            service_tick(self.publisher, self.context)
        staged = self.model.with_name('.ticket-' + request['payload']['id'])
        self.assertFalse(self.model.exists())
        self.assertFalse(record.exists())
        self.assertEqual((staged / 'archive/weights.pt').read_text(), 'a')
        new_build = self.model_build(self.model, 'b')
        service_tick(self.publisher, self.context)
        receipt = self.server.receive(peer, request)
        self.assertIsNotNone(receipt)
        self.assertEqual((receipt or {})['payload']['status'], 'succeeded')
        self.assertFalse(staged.exists())
        service_tick(self.publisher, self.context)
        self.assertEqual(receipt, self.server.receive(peer, request))
        self.deliver_receipts()
        self.assertEqual(self.send('restore_archive')['status'], 'rejected')
        self.assertEqual(self.send('restore_archive', 'recovered')['status'], 'succeeded')
        restored = self.model.with_name('gru@recovered')
        for path, build in [(self.model, new_build), (restored, self.build)]:
            self.assertEqual(json.loads((path / 'metadata/property.jsonl').read_text()), build)
            self.assertEqual((path / 'archive/weights.pt').read_text(), build['fingerprint'][0])
        self.assertEqual((restored / 'snapshot/predictions').read_text(), 'a')
        self.assertEqual(len(list(self.context.model_archive.rglob('*.zip'))), 1)

    def test_local_copy_batch_rejects_native_model_before_any_move(self):
        ctx = self.context_for(self.receiver)
        ctx.state.mkdir(parents=True, exist_ok=True)
        from src.proj import PATH

        for key, value in {'model': ctx.model_root, 'model_nn': ctx.model_root / 'nn',
                           'model_archive': ctx.model_archive}.items():
            self.enterContext(patch.object(PATH, key, value))
        native_path = ctx.model_root / 'nn' / 'gru@native'
        self.model_build(native_path, 'b')
        rows = inventory(ctx).values()
        native, = [r for r in rows if not r['external']]
        external = self.row(self.build)
        copy_plan, = manage(ctx, 'archive', [{'id': external['id']}], copies_only=True)
        self.assertTrue(copy_plan['ok'])
        items = [copy_plan, {'id': native['id'], 'external': True}]
        for operation in ('archive', 'restore_archive'):
            for apply in (False, True):
                with self.assertRaisesRegex(ValueError, 'only received copies'):
                    manage(ctx, operation, items, apply=apply, copies_only=True)
        self.assertTrue(native_path.exists())
        self.assertFalse((ctx.state / 'model_history.json').exists())
        for op in ('archive', 'restore_archive'):
            row = self.row(self.build)
            plan, = manage(ctx, op, [{'id': row['id']}], copies_only=True)
            moved, = manage(ctx, op, [plan], copies_only=True, apply=True)
            self.assertTrue(moved['ok'], moved)
        self.assertEqual(Path(self.row(self.build)['path']), Path(external['path']))
        self.assertTrue(manage(ctx, 'archive', [{'id': native['id']}], entry='cli')[0]['ok'])

    def test_unwritable_share_does_not_block_ssh_or_next_ticket(self):
        peer = TicketPeer(self.publisher)
        requests = [self.queue(build) for build in (self.build, self.another_build('second', 'b'))]
        for request in requests:
            self.server.receive(peer, request)
        receipts = self.server.share / 'receipts'

        def no_space(path, data):
            if path.parent == receipts:
                raise OSError('Shared volume is full')
            atomic_json(path, data)

        with patch('src.res.model.workflow.model_management.tickets.atomic_json', side_effect=no_space):
            service_tick(self.publisher, self.context)
        for request in requests:
            receipt = self.server.receive(peer, request)
            self.assertEqual((receipt or {})['payload']['status'], 'succeeded')
        self.assertFalse(receipts.exists())
        with patch('src.res.model.workflow.model_management.tickets.apply_ticket') as execute:
            service_tick(self.publisher, self.context)
            self.deliver_receipts()
            execute.assert_not_called()
        self.assertEqual([r['status'] for r in self.store.list()], ['succeeded', 'succeeded'])

    def test_rotation_recovers_completed_and_pending_without_blocking_new_build(self):
        peer = TicketPeer(self.publisher)
        done = self.queue(self.build)
        self.server.receive(peer, done)
        service_tick(self.publisher, self.context)
        original = (self.server.receive(peer, done) or {})['payload']
        pending = self.queue(self.another_build('pending', 'b'))
        self.server.receive(peer, pending)
        # Include an old-release completed item still present in the private inbox.
        atomic_json(self.server.state / 'inbox' / (original['id'] + '.json'), done)
        with patch('subprocess.run', side_effect=subprocess.TimeoutExpired('ssh', 8)):
            service_tick(self.receiver)
        self.transfer('requests', self.store, self.server)
        for config in (self.publisher, self.receiver):
            pairing = config.state / 'model_ticket_peer.json'
            values = json.loads(pairing.read_text())
            pairing.write_text(json.dumps(values | {'key': '24' * 32}))
        peer = TicketPeer(self.publisher)
        with self.assertRaisesRegex(ValueError, 'signature'):
            self.server.receive(peer, pending)
        fresh = self.queue(self.another_build('fresh', 'c'))
        self.server.receive(peer, fresh)
        service_tick(self.publisher, self.context)
        self.assertTrue(self.model.with_name('gru@pending').exists())
        self.assertFalse(self.model.with_name('gru@fresh').exists())
        re_signed = peer.envelope('request', done['payload'])
        self.assertEqual(peer.verify('receipt', self.server.receive(peer, re_signed) or {}), original)
        # Syncthing alone replaces the old pending signature and delivers all receipts.
        self.deliver_receipts()
        self.transfer('requests', self.store, self.server)
        service_tick(self.publisher, self.context)
        self.deliver_receipts()
        self.assertFalse(self.model.with_name('gru@pending').exists())
        self.assertEqual([r['status'] for r in self.store.list()], ['succeeded'] * 3)
        self.assertEqual(len(list(self.context.model_archive.rglob('*.zip'))), 3)

    def test_disconnect_duplicate_and_rebuild_restore(self):
        saved = self.send('archive')
        self.assertEqual(saved['status'], 'succeeded', saved)
        self.assertFalse(self.model.exists())
        self.assertTrue(self.row(self.build)['server_archived'])
        self.assertFalse(self.row(self.build)['archived'])
        package = Path(saved['result']['package'])
        envelope = json.loads((self.store.share / 'requests' / (saved['id'] + '.json')).read_text())
        prior = self.server.receive(TicketPeer(self.publisher), envelope)
        service_tick(self.publisher, self.context)
        self.assertEqual(self.server.receive(TicketPeer(self.publisher), envelope), prior)
        self.assertTrue(package.is_file())
        new = self.model_build(self.model, 'b')
        self.publish(self.model, self.name, 'rebuilt', new)
        self.sync_artifacts()
        refused = self.send('restore_archive')
        self.assertEqual(refused['status'], 'rejected', refused)
        self.assertIn('Target is occupied', refused['error'])
        self.assertEqual(self.row(self.build)['last_ticket']['id'], refused['id'])
        self.assertTrue(self.row(self.build)['server_archived'])
        self.assertNotIn('last_ticket', self.row(new))
        restored = self.send('restore_archive', 'ticket-recovered')
        self.assertEqual(restored['status'], 'succeeded', restored)
        restored_path = self.model.with_name('gru@ticket-recovered')
        self.assertEqual((restored_path / 'snapshot/predictions').read_text(), 'a')
        self.assertEqual((restored_path / 'archive/weights.pt').read_text(), 'a')
        self.assertEqual((self.model / 'archive/weights.pt').read_text(), 'b')
        self.assertEqual(self.row(self.build)['server_name'], 'nn@gru@ticket-recovered')
        self.assertFalse(self.row(self.build)['server_archived'])

    def test_ssh_submission_timeout_then_shared_delivery(self):
        ticket = self.store.create(self.row(self.build), 'archive', '', True)
        self.store.confirm(ticket['id'])
        peer = TicketPeer(self.publisher)

        def interrupted_ssh(*_, **kwargs):
            self.server.receive(peer, json.loads(kwargs['input']))
            raise subprocess.TimeoutExpired('ssh', 8)

        with patch('subprocess.run', side_effect=interrupted_ssh):
            service_tick(self.receiver)
        self.assertEqual(self.store.list()[-1]['status'], 'queued')
        service_tick(self.publisher, self.context)
        self.transfer('requests', self.store, self.server)
        service_tick(self.publisher, self.context)

        def receipt_over_ssh(*_, **kwargs):
            receipt = self.server.receive(peer, json.loads(kwargs['input']))
            return subprocess.CompletedProcess('ssh', 0, stdout=json.dumps(receipt))

        with patch('subprocess.run', side_effect=receipt_over_ssh):
            service_tick(self.receiver)
        final, = self.store.list()
        self.assertEqual(final['status'], 'succeeded')
        self.assertFalse(self.model.exists())
        self.assertEqual(len(list(self.context.model_archive.rglob('*.zip'))), 1)

    def test_pause_and_rename_publication_sequence(self):
        from src.res.model.core.model_path import ModelPath
        from src.res.model.workflow.model_update import automatic_model_eligible, update_paused
        from src.res.model.workflow.model_update_graph import collect_dependencies

        model = ModelPath(self.name)
        with (self.model / 'metadata/property.jsonl').open('a') as file:
            file.write(json.dumps({'kind': 'initial_training', 'completed_by': 'fit'}) + '\n')
        self.assertTrue(automatic_model_eligible(model))
        self.assertEqual(self.send('pause')['status'], 'succeeded')
        self.assertFalse(automatic_model_eligible(model))
        self.assertFalse(collect_dependencies()['entries']['nn/gru@ticket-st']['root'])
        self.assertTrue(update_paused(self.model, self.build['fingerprint']))
        self.assertFalse(update_paused(self.model, 'b' * 32))
        self.assertEqual(self.send('enable')['status'], 'succeeded')
        self.assertTrue(automatic_model_eligible(model))
        self.assertFalse(update_paused(self.model, self.build['fingerprint']))
        self.assertEqual(self.send('archive')['status'], 'succeeded')
        self.assertEqual(self.send('restore_archive')['status'], 'succeeded')
        self.assertTrue(update_paused(self.model, self.build['fingerprint']))
        self.assertEqual((self.model / 'archive/weights.pt').read_text(), 'a')
        renamed = self.send('rename', 'ticket-renamed@3')
        self.assertEqual(renamed['status'], 'succeeded', renamed)
        new_name = renamed['result']['name']
        target = self.model.with_name('gru@ticket-renamed@3')
        (target / 'logs/train.md').write_text('after rename')
        result = self.publish(target, new_name, 'new-name', self.build)
        self.assertEqual(result['manifest']['build_sequence'], 2)
        self.sync_artifacts()
        (folder, _), = list(archived_builds(self.receiver))
        self.assertEqual((folder / 'logs/train.md').read_text(), 'after rename')


    def test_retirement_requires_proof_and_irreversibly_replaces_all_packages(self):
        from src.res.model.workflow.model_management import policy
        from src.res.model.workflow.model_management.build_archive import restore_build

        with self.assertRaises(ValueError):
            self.store.create(self.row(self.build), 'archive', '', False)
        draft = self.store.create(self.row(self.build), 'retire', 'data issue', False)
        with self.assertRaises(ValueError):
            self.store.confirm(draft['id'], 'incorrect')
        atomic_json(self.model / 'snapshot/model_manifest.json', {'old': True})
        full = self.send('archive')
        self.assertEqual(self.send('restore_archive')['status'], 'succeeded')
        second = self.send('archive')
        retired = self.send('retire', 'data issue')
        self.assertEqual(retired['status'], 'succeeded', retired)
        for ticket in (full, second):
            self.assertFalse(Path(ticket['result']['package']).exists())
        package = Path(retired['result']['package'])
        with self.assertRaisesRegex(ValueError, 'inspection only'):
            restore_build(package, self.root / 'unpacked', {k: retired[k] for k in ('host', 'build', 'fingerprint')})
        with ZipFile(package) as z:
            self.assertFalse(any(path.startswith('model/snapshot/') for path in z.namelist()))
            self.assertEqual(json.loads(z.read('model/metadata/model_manifest.json')), {'old': True})
            self.assertEqual(z.read('model/archive/weights.pt'), b'a')
            self.assertEqual(json.loads(z.read('model/metadata/model_retirement.json'))['reason'], 'data issue')
        self.assertEqual(self.send('restore_archive')['status'], 'rejected')
        self.assertEqual(self.send('purge', 'cleanup')['status'], 'rejected')
        self.assertTrue(package.exists())
        self.assertTrue(policy.purge_after('2026-12-01T00:00:00+00:00').day == 8)
        record = self.server.state / 'builds' / (self.build['fingerprint'] + '.json')
        atomic_json(record, json.loads(record.read_text()) | {'retired_at': '2000-01-01T00:00:00+00:00'})
        with patch('src.res.model.workflow.model_management.receiver.delete_received', side_effect=BlockingIOError):
            self.assertEqual(self.send('purge', 'cleanup')['status'], 'queued')
        self.assertFalse(package.exists())
        self.assertTrue(list(archived_builds(self.receiver)))
        service_tick(self.receiver, self.context_for(self.receiver))
        self.assertEqual(self.store.list()[-1]['status'], 'succeeded')
        self.assertFalse(list(archived_builds(self.receiver)))
        late = self.model_build(self.model, 'a')
        (self.model / 'logs/train.md').write_text('late report')
        self.publish(self.model, self.name, 'late', late)
        self.sync_artifacts()
        self.assertFalse(list(archived_builds(self.receiver)))

    def test_retire_active_and_reject_conflicting_metadata(self):
        self.assertEqual(self.send('purge', 'cleanup')['status'], 'rejected')
        atomic_json(self.model / 'metadata/model_manifest.json', {'version': 2})
        atomic_json(self.model / 'snapshot/model_manifest.json', {'version': 1})
        self.assertEqual(self.send('retire', 'bad data')['status'], 'rejected')
        self.assertTrue(self.model.exists())
        atomic_json(self.model / 'snapshot/model_manifest.json', {'version': 2})
        retired = self.send('retire', 'bad data')
        self.assertEqual(retired['status'], 'succeeded', retired)
        self.assertFalse(self.model.exists())
        self.assertTrue(self.row(self.build)['retired_at'])

    def test_migrate_archived_copy_hidden(self):
        from src.res.model.workflow.model_management.receiver import migrate_copies

        context = self.context_for(self.receiver)
        context.state.mkdir(parents=True, exist_ok=True)
        row = self.row(self.build)
        plan, = manage(context, 'archive', [{'id': row['id']}])
        manage(context, 'archive', [plan], apply=True)
        migrate_copies(context)
        migrate_copies(context)
        migrated = self.row(self.build)
        self.assertTrue(migrated['hidden'])
        self.assertFalse(migrated['archived'])
        self.assertEqual(migrated['path'], row['path'])

    def test_migration_resumes_after_last_copy_moved_before_index_update(self):
        from src.res.model.workflow.model_management import MOVE_JOURNAL, operation_history
        from src.res.model.workflow.model_management.receiver import migrate_copies

        context = self.context_for(self.receiver)
        context.state.mkdir(parents=True, exist_ok=True)
        row = self.row(self.build)
        plan, = manage(context, 'archive', [{'id': row['id']}])
        manage(context, 'archive', [plan], apply=True)
        with patch('src.res.model.workflow.model_management.operations.update_state', side_effect=OSError):
            migrate_copies(context)
        self.assertTrue((context.state / MOVE_JOURNAL).is_file())
        self.assertTrue(Path(row['path']).is_dir())
        migrate_copies(context)
        migrate_copies(context)
        self.assertFalse((context.state / MOVE_JOURNAL).exists())
        self.assertTrue(self.row(self.build)['hidden'])
        self.assertEqual(len(operation_history(context)[-1]['changes']), 1)

    def test_migration_leaves_interrupted_manual_move_for_its_owner(self):
        from src.res.model.workflow.model_management import MOVE_JOURNAL
        from src.res.model.workflow.model_management.receiver import migrate_copies

        context = self.context_for(self.receiver)
        context.state.mkdir(parents=True, exist_ok=True)
        row = self.row(self.build)
        plan, = manage(context, 'archive', [{'id': row['id']}])
        with patch('src.res.model.workflow.model_management.operations.update_state', side_effect=OSError):
            manage(context, 'archive', [plan], apply=True)
        pending = context.state / MOVE_JOURNAL
        original = pending.read_bytes()
        migrate_copies(context)
        self.assertEqual(pending.read_bytes(), original)
        self.assertTrue(self.row(self.build)['archived'])

    def test_retry_rechecks_worklist_and_production_guard(self):
        from src.res.model.lifecycle.manager import ModelLifecycle

        peer = TicketPeer(self.publisher)
        envelope = self.queue(self.build)
        self.server.receive(peer, envelope)
        with patch('src.res.model.workflow.model_management.server_operations.pack_build', side_effect=OSError):
            service_tick(self.publisher, self.context)
        self.assertIsNone(self.server.receive(peer, envelope))
        (self.worklists / 'training.yaml').write_text('fit: [ticket-st]\n')
        service_tick(self.publisher, self.context)
        self.deliver_receipts()
        self.assertIn('worklist', self.store.list()[-1]['error'])
        self.assertEqual(self.send('retire', 'worklist')['status'], 'rejected')
        with patch.object(ModelLifecycle, 'production_names', return_value={self.name}):
            self.assertIn('Production', self.send('pause')['error'])
            self.assertIn('Production', self.send('retire', 'production')['error'])
        self.assertTrue(self.model.exists())

    def test_service_uses_monitor_lock_and_experiment_discovery(self):
        from src.proj import PATH
        from src.res.model.workflow.model_management import ticket_service

        state = self.root / 'local' / 'learndl_monitor'
        config = self.receiver
        with (patch('src.proj.PATH.local', state.parent),
              patch.object(ticket_service.Config, 'load', return_value=config),
              patch.object(ticket_service, 'service_tick') as tick,
              patch('src.ops.experiment_instances.discover_instances', return_value=[]) as discover):
            self.assertEqual(ticket_service.main(['tick']), 0)
            self.assertIs(tick.call_args.args[0], config)
            context = tick.call_args.args[1]
            self.assertEqual(context.state, state / 'model_preview')
            self.assertEqual(context.instance_lock, state / 'experiments/operations.lock')
            self.assertEqual(context.running_instances(), [])
            discover.assert_called_once_with(state / 'experiments', PATH.main)

    def test_signed_inventory(self):
        service_tick(self.publisher, self.context)
        self.store.share.mkdir(parents=True, exist_ok=True)
        path = self.store.share / 'catalog.json'
        shutil.copyfile(self.server.share / 'catalog.json', path)
        row = self.row(self.build)
        self.assertEqual(row['snapshot_bytes'], 1)
        self.assertEqual(row['auto_status'], 'unfinished')
        tampered = json.loads(path.read_text())
        tampered['payload']['rows'][self.build['fingerprint']]['auto_status'] = 'paused'
        atomic_json(path, tampered)
        self.assertNotIn('auto_status', self.row(self.build))

    def test_dependency_blocks_archive_and_retirement(self):
        entry = dict(name='child', build='b' * 32, unreadable=False, references=[['build', self.build['fingerprint'], 'hidden']])
        with patch('src.res.model.workflow.model_management.policy._dependencies', return_value={'child': entry}):
            self.assertEqual(self.send('archive')['status'], 'rejected')
            self.assertEqual(self.send('retire', 'invalid')['status'], 'rejected')
            self.assertEqual(self.send('pause')['status'], 'succeeded')
        self.assertTrue(self.model.exists())


if __name__ == '__main__':
    unittest.main()
