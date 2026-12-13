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

from src.automation.baidu_backup.state_bundle import BasePoint, StateSource, capture_state, inspect_state
from src.automation.baidu_backup.state_crypto import open_state, seal_state, verify_seal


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

        from src.automation.baidu_backup.state_publish import completed_point, publish_state, verify_base
        from src.automation.baidu_backup.remote import RemoteError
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


    def test_app_export_uses_owned_receipt_ledger_and_leaves_peer_secret_out(self):
        from subprocess import CompletedProcess
        from types import SimpleNamespace
        from unittest.mock import patch

        from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

        from src.automation.artifact_exchange.core import Config
        from src.automation.backup_state_export import main
        from src.automation.remote_operations.service import receipt_database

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
            public_path, private_path = root / 'recovery-public.pem', root / 'signing-private.pem'
            recovery, signer = X25519PrivateKey.generate(), Ed25519PrivateKey.generate()
            public_path.write_bytes(recovery.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
            private_path.write_bytes(signer.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
            private_path.chmod(0o600)
            backup = root / 'backup'
            point = BasePoint(11, '5' * 32, '6' * 64)
            with (patch('src.proj.PATH', SimpleNamespace(main=root, runtime=runtime)),
                  patch('src.automation.backup_state_export.Config.load', return_value=config),
                  patch('src.automation.backup_state_export.state_dir', return_value=backup),
                  patch('src.automation.backup_state_export.subprocess.run',
                        return_value=CompletedProcess(['git'], 0, '7' * 40, ''))):
                self.assertEqual(main(['--base-sequence', '11', '--base-id', point.batch_id,
                    '--base-sha256', point.manifest_sha256, '--recovery-public', str(public_path),
                    '--signing-private', str(private_path)]), 0)
            output, = backup.glob('sealed-runtime-state/*.state')
            payload = open_state(output.read_bytes(), recovery, signer.public_key(), binding=point.binding())
            with ZipFile(BytesIO(payload)) as archive:
                self.assertEqual(set(archive.namelist()), {'remote/receipts.sqlite', 'manifest.json'})
            self.assertEqual(inspect_state(payload)['host'], 'lab')
