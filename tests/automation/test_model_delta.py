"""Exercise mixed file/block updates and exact restoration without the live share."""
from __future__ import annotations

import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import zipfile

from src.ops.artifact_exchange import core, receiver
from src.ops.artifact_exchange.core import ArtifactSpec, publish_artifacts, retry
from src.shared.artifact_config import Config
from src.ops.artifact_exchange.receiver import receive
from src.ops.artifact_exchange.model_builds import archived_builds
from src.shared.file_ops import file_sha256

__all__ = ['ModelDeltaTest']


class ModelDeltaTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        shared = self.root / 'share'
        (shared / '.stfolder').mkdir(parents=True)
        self.pub = Config(True, 'publisher', shared, self.root / 'sender', self.root / 'source', source_host='server')
        self.rec = Config(True, 'receiver', shared, self.root / 'recv', self.root / 'results', source_host='mac')
        self.source = self.root / 'train.md'
        self.small = self.root / 'test.md'
        self.small.write_text('test')
        self.initial = Random(42).randbytes(270000)
        self.specs = [ArtifactSpec(path, category='model_training', experiment='nn@gru', destination='logs')
                      for path in (self.source, self.small)]
        self.build = {'fingerprint': '9' * 32, 'name': 'build20261223.112359.0'}
        self.first = self.send('initial', self.initial)
        self.assertNotIn('delta_key', self.first['manifest'])
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        self.folder, _ = next(archived_builds(self.rec))
        self.dest = self.folder / 'logs/train.md'

    def send(self, name, payload, **options):
        self.source.write_bytes(payload)
        record, = publish_artifacts('model_training', name, self.specs, config=self.pub, build=self.build, **options)
        self.assertEqual(record['status'], 'published')
        return record

    def path(self, record):
        return self.pub.inbox / record['route'] / record['filename']

    def test_round_trip_retains_logical_sizes_and_recovers_interrupted_commit(self):
        changed = self.initial + b'more'
        packet = self.send('next', changed)
        item, = packet['manifest']['files']
        self.assertLess(item['delta']['size'], len(changed) // 2)
        self.assertEqual(item['size'], len(changed))
        with zipfile.ZipFile(self.path(packet)) as archive:
            # A legacy reader requiring payload/ for every member must retain this packet.
            self.assertEqual(set(archive.namelist()), {'manifest.json', 'delta/logs/train.md'})
        atomic = receiver.atomic_json

        def crash(path, values):
            if path.parent.name == 'received':
                raise OSError('Interrupted before receipt')
            atomic(path, values)

        with patch.object(receiver, 'atomic_json', side_effect=crash):
            self.assertEqual(receive(self.rec)[0]['status'], 'failed')
        self.assertTrue(self.path(packet).is_file())
        self.assertEqual(self.dest.read_bytes(), changed)
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        self.assertFalse(self.path(packet).exists())
        self.assertEqual(next(archived_builds(self.rec))[1]['files']['logs/train.md']['sha256'], file_sha256(self.dest))
        self.assertEqual(self.source.read_bytes(), changed)
        self.assertEqual(retry(self.pub), [])
        self.assertFalse((self.pub.state / 'outbox' / packet['outbox_key'] / packet['id']).exists())

    def test_missing_base_repaired_from_exact_version_even_after_later_overwrite(self):
        changed = b'more' + self.initial
        self.small.write_text('new')
        second = self.send('second', changed)
        self.dest.write_text('unrelated')
        failure, = receive(self.rec)
        self.assertEqual(failure['status'], 'failed')
        self.assertIn('requested full', failure['error'])
        self.assertEqual(self.dest.read_text(), 'unrelated')
        self.assertEqual((self.folder / 'logs/test.md').read_text(), 'test')
        third = self.send('third', self.initial + b'third')
        self.assertEqual(retry(self.pub, category='production'), [])
        receiver._receive(self.path(second), self.rec)
        self.assertEqual(self.dest.read_bytes(), changed)
        self.assertEqual((self.folder / 'logs/test.md').read_text(), 'new')
        receiver._receive(self.path(third), self.rec)
        self.assertEqual(self.dest.read_bytes(), self.initial + b'third')
        self.assertEqual(retry(self.pub), [])
        self.assertFalse(list((self.pub.shared_root / 'runtime/member_delta').glob('*/*/*')))

    def test_repair_notice_cannot_read_unrelated_source(self):
        packet = self.send('second', self.initial + b'different')
        self.dest.unlink()
        self.assertEqual(receive(self.rec)[0]['status'], 'failed')
        notice = next(self.pub.shared_root.rglob('*.request.json'))
        detail = json.loads(notice.read_text())
        notice.write_text(json.dumps(detail | {'key': self.first['outbox_key']}))
        self.assertEqual(retry(self.pub)[0]['status'], 'failed')
        self.assertEqual(list(notice.parent.iterdir()), [notice])
        self.assertTrue(self.path(packet).is_file())

    def test_full_reconciliation_and_cold_cache_never_require_a_patch(self):
        packet = self.send('inventory', self.initial + b'add', receiver_inventory={})
        self.assertNotIn('delta_key', packet['manifest'])
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        for base in (self.pub.state / 'member_delta').glob('*/*/*'):
            base.write_bytes(b'wrong')
        packet = self.send('cold', self.initial + b'append')
        self.assertNotIn('delta_key', packet['manifest'])
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        self.assertEqual(self.dest.read_bytes(), self.initial + b'append')

    def test_only_missing_members_requested_and_repair_ack_is_idempotent(self):
        self.small.write_bytes(Random(4).randbytes(240000))
        self.send('add-test', self.initial)
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        self.small.write_bytes(self.small.read_bytes() + b'test phase')
        record = self.send('two', self.initial + b'fit phase')
        self.assertTrue(all('delta' in item for item in record['manifest']['files']))
        self.dest.unlink()
        self.assertIn('requested full', receive(self.rec)[0]['error'])
        request, = self.pub.shared_root.rglob('*.request.json')
        raw = request.read_bytes()
        with core.locked(self.pub, 'publish'):
            with self.assertRaises(BlockingIOError):
                retry(self.pub, category='production')
        self.assertEqual(retry(self.pub), [])
        self.assertEqual(retry(self.pub, category='production'), [])
        self.assertEqual(set(request.parent.iterdir()), {request, request.parent / file_sha256(self.source)})
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        self.assertEqual(self.dest.read_bytes(), self.source.read_bytes())
        self.assertEqual((self.folder / 'logs/test.md').read_bytes(), self.small.read_bytes())
        self.assertEqual(retry(self.pub, category='production'), [])
        # A request can arrive after the receiver ACK has reached the source.
        request.parent.mkdir(exist_ok=True)
        request.write_bytes(raw)
        self.assertEqual(retry(self.pub), [])
        self.assertFalse(request.exists())

    def test_receiver_limit_includes_reconstructed_members_and_retains_packet(self):
        packet = self.send('limit', self.initial + b'changed')
        self.rec.max_bytes = 125000
        self.assertLess(self.path(packet).stat().st_size, self.rec.max_bytes)
        self.assertIn('Reconstructed archive exceeds', receive(self.rec)[0]['error'])
        self.assertTrue(self.path(packet).is_file())
        self.assertEqual(self.dest.read_bytes(), self.initial)
        self.rec.max_bytes = 500000
        self.assertEqual(receive(self.rec)[0]['status'], 'received')

    def test_no_receiver_capability_keeps_full_legacy_wire_and_compresses_text(self):
        for receipt in (self.pub.shared_root / 'runtime/model_receipts').glob('*/*.json'):
            receipt.unlink()
        packet = self.send('legacy', self.initial + b'x' * 300000)
        self.assertNotIn('delta_key', packet['manifest'])
        with zipfile.ZipFile(self.path(packet)) as archive:
            info = archive.getinfo('payload/logs/train.md')
            self.assertLess(info.compress_size, info.file_size * 0.6)
            self.assertEqual(archive.read(info), self.source.read_bytes())
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
