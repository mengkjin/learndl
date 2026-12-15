"""Validate state snapshots, signed encryption and backup-point binding."""
from __future__ import annotations

from contextlib import closing
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from src.ops.baidu_backup.state_bundle import BasePoint, StateSource, capture_state, inspect_state
from src.ops.baidu_backup.state_crypto import open_state, seal_state, verify_seal


class StateBundleTest(unittest.TestCase):
    def test_live_sqlite_and_optional_missing_entry_seal_without_plaintext(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            db = root / 'source.sqlite'
            base = BasePoint(21, '1' * 32, '2' * 64)
            with closing(sqlite3.connect(db)) as active:
                active.execute('PRAGMA journal_mode=WAL')
                active.execute('CREATE TABLE receipt (id TEXT)')
                active.execute('INSERT INTO receipt VALUES (?)', ('synthetic-signed-request',))
                active.commit()
                self.assertTrue(db.with_name(db.name + '-wal').exists())
                raw = capture_state(
                    [StateSource('remote/receipts.sqlite', db, 'sqlite'),
                     StateSource('gpu/hours.sqlite', root / 'missing.sqlite', 'sqlite', required=False)],
                    host='test-server', git_revision='3' * 40, base=base, staging=root)
                self.assertEqual([row[0] for row in active.execute('SELECT id FROM receipt')], ['synthetic-signed-request'])
            metadata = inspect_state(raw)
            self.assertEqual(metadata['base']['sequence'], 21)
            self.assertEqual(metadata['coverage'], {'gpu/hours.sqlite': 'missing'})
            with ZipFile(BytesIO(raw)) as archive:
                restored = root / 'isolated.sqlite'
                restored.write_bytes(archive.read('remote/receipts.sqlite'))
            with closing(sqlite3.connect(restored)) as copy:
                self.assertEqual(copy.execute('select id from receipt').fetchall(), [('synthetic-signed-request',)])
            recipient = X25519PrivateKey.generate()
            signer = Ed25519PrivateKey.generate()
            sealed = seal_state(raw, recipient.public_key(), signer, binding=base.binding())
            self.assertNotIn(raw, sealed)
            self.assertNotIn(b'test-server', sealed)
            verify_seal(sealed, recipient.public_key(), signer.public_key(), binding=base.binding())
            recovered = open_state(sealed, recipient, signer.public_key(), binding=base.binding())
            self.assertEqual(recovered, raw)

    def test_rejects_wrong_point_keys_and_ciphertext(self):
        recipient = X25519PrivateKey.generate()
        signer = Ed25519PrivateKey.generate()
        base = BasePoint(2, 'a' * 32, 'b' * 64)
        different_point = BasePoint(3, 'a' * 32, 'b' * 64)
        sealed = seal_state(b'sample', recipient.public_key(), signer, binding=base.binding())
        with self.assertRaisesRegex(ValueError, 'key or format'):
            open_state(sealed, recipient, signer.public_key(), binding=different_point.binding())
        with self.assertRaisesRegex(ValueError, 'key or format'):
            open_state(sealed, X25519PrivateKey.generate(), signer.public_key(), binding=base.binding())
        with self.assertRaisesRegex(ValueError, 'authentication failed'):
            open_state(sealed[:-1] + bytes([sealed[-1] ^ 1]), recipient, signer.public_key(), binding=base.binding())

    def test_excludes_credentials_and_link_members(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            private = root / 'credential.json'
            private.write_text('{"secret":"demo"}')
            link = root / 'evidence.json'
            link.symlink_to(private)
            identity = {'host': 'test', 'git_revision': '3' * 40,
                        'base': BasePoint(1, '1' * 32, '2' * 64), 'staging': root}
            for path in (private, link):
                with self.assertRaises(ValueError):
                    capture_state([StateSource('ledger/evidence.json', path, 'document')], **identity)

    def test_required_sources_fail_with_no_archive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with self.assertRaises(FileNotFoundError):
                capture_state([StateSource('ledger/main.sqlite', root / 'main.sqlite', 'sqlite')],
                              host='test', git_revision='4' * 40,
                              base=BasePoint(2, '1' * 32, '2' * 64), staging=root)

    def test_isolated_cloud_binding_and_idempotent_publish(self):
        import json
        from dataclasses import asdict
        from hashlib import sha256

        from src.ops.baidu_backup.state_publish import completed_point, publish_state, verify_base
        from src.ops.baidu_backup.remote import RemoteError
        from tests.automation.test_baidu_backup import Cloud

        with TemporaryDirectory() as directory:
            root = Path(directory)
            cloud = Cloud()
            batch = {'id': 'a' * 32, 'seq': 1}
            manifest = root / 'base-manifest'
            manifest.write_text(json.dumps({'format': 1, 'batch': batch, 'complete_scan': True}))
            identity = sha256(manifest.read_bytes()).hexdigest()
            base = BasePoint(1, batch['id'], identity)
            reference = cloud.upload(manifest, cloud.root + '/manifests/old-data-models')
            marker = root / 'base-commit'
            marker.write_text(json.dumps({'format': 1, 'batch': batch, 'manifest': {
                'fs_id': reference['fs_id'], 'bytes': reference['size'], 'sha256': identity}}))
            cloud.upload(marker, cloud.root + f"/commits/{base.sequence:016d}-{base.batch_id}.json")
            old_keys = set(cloud.objects)
            verify_base(cloud, base)
            self.assertEqual(completed_point(cloud, 1), base)
            recovery = X25519PrivateKey.generate()
            signing = Ed25519PrivateKey.generate()
            sealed = seal_state(b'isolated data', recovery.public_key(), signing, binding=base.binding())
            cloud.fail_commit = True
            with self.assertRaisesRegex(RemoteError, 'simulated interruption'):
                publish_state(cloud, base, sealed, recovery.public_key(), signing.public_key(), staging=root)
            record = publish_state(cloud, base, sealed, recovery.public_key(), signing.public_key(), staging=root)
            self.assertEqual(record['base'], asdict(base))
            self.assertEqual(record, publish_state(cloud, base, sealed, recovery.public_key(), signing.public_key(), staging=root))
            self.assertEqual(len(set(cloud.objects) - old_keys), 2)
            self.assertTrue(all('/runtime-state-v1/' in name for name in set(cloud.objects) - old_keys))
            with self.assertRaisesRegex(ValueError, 'key or format'):
                publish_state(cloud, BasePoint(2, batch['id'], identity), sealed,
                              recovery.public_key(), signing.public_key(), staging=root)


    def test_large_local_delivery_receipt_exports_only_compact_identifiers(self):
        import json

        from src.ops.artifact_exchange.core import Config
        from src.ops.backup_state_export import _MAX_RECEIPT_BYTES, _publication_history

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = Config(enabled=True, role='publisher', source_host='lab',
                            shared_root=root / 'share', state=root / 'state')
            receipt = config.state / 'outbox' / ('1' * 64) / 'delivery.json'
            receipt.parent.mkdir(parents=True)
            paths = [f'results/subdir/report_{i:05d}.csv' for i in range(8000)]
            manifest = {'run_id': '4' * 32, 'artifacts': [{'paths': paths}],
                        'files': [{'path': path, 'size': 100, 'sha256': '5' * 64} for path in paths]}
            sources = [{'source': str(root / path), 'sha256': '5' * 64} for path in paths]
            receipt.write_text(json.dumps({'id': '2' * 32, 'status': 'published', 'sha256': '3' * 64,
                                           'manifest': manifest, 'source_files': sources}))
            self.assertGreater(receipt.stat().st_size, 2 * 1024**2)
            target = root / 'deliveries.json'
            _publication_history(config, target)
            self.assertEqual(json.loads(target.read_text()), {'schema': 1, 'deliveries': [
                {'outbox_key': '1' * 64, 'artifact_id': '2' * 32, 'sha256': '3' * 64,
                 'run_id': '4' * 32, 'build': None}]})
            with receipt.open('r+b') as stream:
                stream.truncate(_MAX_RECEIPT_BYTES + 1)
            with self.assertRaisesRegex(ValueError, 'read budget'):
                _publication_history(config, root / 'oversize.json')

    def test_app_export_uses_owned_receipt_ledger_and_leaves_peer_secret_out(self):
        import json
        from subprocess import CompletedProcess
        from types import SimpleNamespace
        from unittest.mock import patch

        from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

        from src.ops.artifact_exchange.core import Config
        from src.ops.backup_state_export import main
        from src.ops.remote_operations.service import receipt_database

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            runtime = root / 'runtime'
            config = Config(enabled=True, role='publisher', source_host='lab', shared_root=root / 'share',
                            state=root / 'state', results=root / 'results')
            database = receipt_database(config)
            database.parent.mkdir(parents=True)
            with closing(sqlite3.connect(database)) as active:
                active.execute('CREATE TABLE evidence (id TEXT)')
                active.execute("INSERT INTO evidence VALUES ('request-a')")
                active.commit()
            (config.state / 'remote_operations_peer.json').write_text('isolated-marker-credential')
            receipt = config.state / 'outbox' / ('1' * 64) / 'delivery.json'
            receipt.parent.mkdir(parents=True)
            receipt.write_text(json.dumps({'id': '2' * 32, 'status': 'published', 'sha256': '3' * 64,
                                           'manifest': {'run_id': '4' * 32},
                                           'sources': ['isolated-private-path']}))
            worklist = root / 'machine' / 'schedule_worklist'
            worklist.mkdir(parents=True)
            (worklist / ('5' * 64 + '.json')).write_text(json.dumps({
                'schedule_name': 'ordinary', 'status': 'success', 'training_run_ids': ['4' * 32],
                'revisions': {'training_request': {'id': 'ordinary-request'},
                              'schedule': {'sha256': '6' * 64, 'content': 'isolated-private-config'}},
            }))
            public_path, private_path = root / 'recovery-public.pem', root / 'signing-private.pem'
            recovery, signer = X25519PrivateKey.generate(), Ed25519PrivateKey.generate()
            public_path.write_bytes(recovery.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
            private_path.write_bytes(signer.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
            private_path.chmod(0o600)
            backup = root / 'backup'
            point = BasePoint(11, '5' * 32, '6' * 64)
            with (patch('src.proj.PATH', SimpleNamespace(main=root, runtime=runtime, app_db=root / 'app', lc_machine=root / 'machine')),
                  patch('src.ops.backup_state_export.Config.load', return_value=config),
                  patch('src.ops.backup_state_export.state_dir', return_value=backup),
                  patch('src.ops.backup_state_export.subprocess.run',
                        return_value=CompletedProcess(['git'], 0, '7' * 40, ''))):
                self.assertEqual(main(['--base-sequence', '11', '--base-id', point.batch_id,
                    '--base-sha256', point.manifest_sha256, '--recovery-public', str(public_path),
                    '--signing-private', str(private_path)]), 0)
            output, = backup.glob('sealed-runtime-state/*.state')
            payload = open_state(output.read_bytes(), recovery, signer.public_key(), binding=point.binding())
            with ZipFile(BytesIO(payload)) as archive:
                self.assertEqual(set(archive.namelist()), {'remote/receipts.sqlite', 'manifest.json',
                    'artifacts/deliveries.json', 'training/remote-request-history.json'})
                deliveries = archive.read('artifacts/deliveries.json')
                self.assertEqual(json.loads(deliveries)['deliveries'][0]['artifact_id'], '2' * 32)
                self.assertNotIn(b'isolated-private-path', deliveries)
                history = archive.read('training/remote-request-history.json')
                self.assertEqual(json.loads(history)['worklist']['5' * 64]['request_id'], 'ordinary-request')
                self.assertNotIn(b'isolated-private-config', history)
            self.assertEqual(inspect_state(payload)['host'], 'lab')

    def test_task_db_snapshot_clears_sensitive_columns_and_leaves_live_db_unchanged(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            path = root / 'task.db'
            with closing(sqlite3.connect(path)) as db:
                db.execute('CREATE TABLE task_records (id TEXT, cmd TEXT, exit_message TEXT, exit_error TEXT)')
                db.execute('INSERT INTO task_records VALUES (?, ?, ?, ?)',
                           ('task-id', 'SECRET_CMD', 'SECRET_EXIT', 'SECRET_ERROR'))
                db.commit()
            source = StateSource('tasks/records.db', path, 'sqlite', scrub_columns=(
                ('task_records', 'cmd'), ('task_records', 'exit_message'), ('task_records', 'exit_error')))
            result = capture_state([source], host='test', git_revision='3' * 40,
                                  base=BasePoint(1, '4' * 32, '5' * 64), staging=root)
            with ZipFile(BytesIO(result)) as archive:
                raw = archive.read('tasks/records.db')
            for sensitive in (b'SECRET_CMD', b'SECRET_EXIT', b'SECRET_ERROR'):
                self.assertNotIn(sensitive, raw)
            self.assertIn(b'task-id', raw)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute('select cmd from task_records').fetchone(), ('SECRET_CMD',))

    def test_source_map_includes_only_the_active_rollback_journal_and_known_tickets(self):
        import json

        from src.ops.artifact_exchange.core import Config
        from src.ops.backup_state_export import ledger_sources

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            control = root / 'control'
            selected = '1' * 32
            planned = control / 'rollback-journal' / selected / '0'
            planned.mkdir(parents=True)
            (planned / '0.before').write_bytes(b'original-file-content')
            (planned / 'receipt.json').write_text('{}')
            (control / 'data-rollback.json').write_text(json.dumps({
                'version':1, 'id':selected, 'requested_at':100.0, 'window':{
                    'trusted':20261201, 'source_start':20261202, 'derived_start':20261101, 'cutoff':20261211,
                },
            }))
            other = control / 'rollback-journal' / ('2' * 32) / '0'
            other.mkdir(parents=True)
            unrelated = other / '0.before'
            unrelated.write_bytes(b'unrelated')
            config = Config(state=root / 'private', shared_root=root / 'share', results=root / 'results')
            base = config.state / 'model_tickets' / 'completed'
            base.mkdir(parents=True)
            (base / 'model_ticket.json').write_text('{}')
            (config.state / 'model_ticket_peer.json').write_text('isolated-credential')
            paths = {item.key: item.path for item in ledger_sources(root / 'runtime', config, control=control)}
            self.assertEqual(paths['rollback/0/0.before'], planned / '0.before')
            self.assertNotIn(unrelated, paths.values())
            self.assertEqual(paths['models/completed/model_ticket.json'], base / 'model_ticket.json')
            self.assertNotIn(config.state / 'model_ticket_peer.json', paths.values())

    def test_state_tick_retries_same_sealed_candidate_and_paces_capture(self):
        from unittest.mock import patch

        from src.ops.baidu_backup.remote import RemoteError
        from src.ops.baidu_backup.state_tick import state_tick
        from tests.automation.test_baidu_backup import Cloud

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = {'state': str(root)}
            cloud = Cloud()
            point = BasePoint(5, '1' * 32, '2' * 64)
            identity = 'f' * 64
            sealed = root / 'sealed-runtime-state' / (identity + '.state')
            sealed.parent.mkdir()
            sealed.write_bytes(b'fixture')
            for key in ('state-recovery.pub', 'state-signing.pub', 'state-signing.key'):
                (root / key).touch()
            with (patch('src.ops.baidu_backup.state_tick._capture', return_value=identity) as capture,
                  patch('src.ops.baidu_backup.state_tick.publish_retained_state',
                        side_effect=[RemoteError('simulated interruption'), {'sha256': identity}]) as publish,
                  patch('src.ops.baidu_backup.state_tick.time', return_value=1000.0) as clock):
                state_tick(config, cloud, point)
                capture.assert_not_called()
                (root / 'state-enabled').touch()
                state_tick(config, cloud, point)
                self.assertTrue((root / 'runtime-state-pending.json').is_file())
                self.assertTrue(sealed.is_file())
                clock.return_value = 1200.0
                state_tick(config, cloud, point)
                self.assertEqual(publish.call_count, 1)
                clock.return_value = 2000.0
                state_tick(config, cloud, point)
                self.assertEqual(publish.call_count, 2)
                self.assertEqual([call.args[-1] for call in publish.call_args_list], [identity, identity])
                capture.assert_called_once_with(config, root, point)
                self.assertFalse((root / 'runtime-state-pending.json').exists())
                self.assertFalse(sealed.exists())
                clock.return_value = 2400.0
                state_tick(config, cloud, point)
                self.assertEqual(capture.call_count, 1)

    def test_recovery_rebuilds_offline_evidence_and_keeps_the_hold(self):
        import json
        from hashlib import sha256

        from src.ops.baidu_backup.state_publish import publish_state
        from src.ops.baidu_backup.state_recover import recover_state
        from tests.automation.test_baidu_backup import Cloud

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            class RecoveryCloud(Cloud):
                def rpc(self, name, **values):
                    if name == 'quota':
                        return {'total': 64 * 1024 * 1024, 'used': 0}
                    return super().rpc(name, **values)

            cloud = RecoveryCloud()
            batch = {'id': 'a' * 32, 'seq': 1}
            document = root / 'cloud-base.json'
            document.write_text(json.dumps({'format': 1, 'batch': batch, 'complete_scan': True, 'files': {},
                                            'deleted': [], 'gaps': {}}))
            point = BasePoint(1, batch['id'], sha256(document.read_bytes()).hexdigest())
            ref = cloud.upload(document, cloud.root + '/manifests/base.json')
            base = root / 'cloud-commit.json'
            base.write_text(json.dumps({'format': 1, 'batch': batch, 'manifest': {
                'fs_id': ref['fs_id'], 'bytes': ref['size'], 'sha256': point.manifest_sha256}}))
            cloud.upload(base, cloud.root + f"/commits/{point.sequence:016d}-{point.batch_id}.json")
            cloud.objects[cloud.root + '/runtime-state-v1'] = (
                {'path': cloud.root + '/runtime-state-v1', 'isdir': 1, 'size': 0, 'fs_id': 0}, b'')
            marker = root / 'data-rollback.json'
            marker.write_text('{"id":"frozen-active-rollback"}')
            dbfile = root / 'remote.sqlite'
            with closing(sqlite3.connect(dbfile)) as source:
                source.execute('CREATE TABLE remote_receipt (receipt TEXT)')
                source.execute('INSERT INTO remote_receipt VALUES (?)', ('{"state":"succeeded"}',))
                source.commit()
            payload = capture_state([StateSource('rollback/data-rollback.json', marker, 'document'),
                                     StateSource('remote/receipts.sqlite', dbfile, 'sqlite')],
                                    host='source-linux', git_revision='f' * 40, base=point, staging=root)
            recipient, signer = X25519PrivateKey.generate(), Ed25519PrivateKey.generate()
            blob = seal_state(payload, recipient.public_key(), signer, binding=point.binding())
            commit = publish_state(cloud, point, blob, recipient.public_key(), signer.public_key(), staging=root)
            reserved = root / 'production'
            reserved.mkdir()
            destination = root / 'clean-recovery'
            with self.assertRaisesRegex(ValueError, 'overlaps'):
                recover_state(cloud, 1, commit['sha256'], recipient, signer.public_key(),
                              reserved / 'attempt', source_host='source-linux', reserved=[reserved])
            with self.assertRaisesRegex(ValueError, 'host and backup point'):
                recover_state(cloud, 1, commit['sha256'], recipient, signer.public_key(),
                              destination, source_host='different-linux', reserved=[reserved])
            self.assertFalse(destination.exists())
            report = recover_state(cloud, 1, commit['sha256'], recipient, signer.public_key(),
                                   destination, source_host='source-linux', reserved=[reserved], restore_base=True)
            self.assertTrue(report['rollback_evidence_present'])
            self.assertEqual(report['remote_operations'], {'succeeded': 1})
            self.assertEqual(report['base_files_recovered'], 0)
            self.assertEqual(report['disposition'], 'review_required')
            self.assertTrue((destination / 'recovery-hold.json').exists())
            self.assertFalse((reserved / 'attempt').exists())
            with self.assertRaisesRegex(ValueError, 'new or empty'):
                recover_state(cloud, 1, commit['sha256'], recipient, signer.public_key(),
                              destination, source_host='source-linux', reserved=[reserved])
    def test_prediction_recovery_reconciliation_checks_keys_before_numbers(self):
        from src.ops.backup_prediction_check import compare_predictions, main

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            reference, candidate = root / 'ref.csv', root / 'candidate.csv'
            reference.write_text('date,secid,value\n20261211,00,0.2\n20261211,01,\n20261211,02,0.3\n')
            candidate.write_text('date,secid,value\n20261211,02,0.3\n20261211,00,0.20001\n20261211,01,\n')
            options = {'date': 20261211, 'column': 'value', 'absolute': .0001, 'relative': 0.}
            report = compare_predictions(reference, candidate, **options)
            self.assertIs(report['passed'], True)
            self.assertEqual(report['compared_values'], 2)
            args = ['--reference', str(reference), '--recovered', str(candidate), '--date', '20261211',
                    '--absolute', '0.0001', '--relative', '0', '--report', str(root / 'report.json')]
            self.assertEqual(main(args), 0)
            self.assertTrue((root / 'report.json').is_file())
            candidate.write_text('date,secid,value\n20261211,00,0.2\n20261211,01,0.4\n20261211,03,0.3\n')
            report = compare_predictions(reference, candidate, **options)
            self.assertIs(report['passed'], False)
            self.assertEqual(report['different_missing_positions'], 1)
            self.assertEqual(report['missing_keys'], 1)
            self.assertEqual(report['extra_keys'], 1)
