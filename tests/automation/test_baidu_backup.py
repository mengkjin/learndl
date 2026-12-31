"""Exercise the backup from capture through cloud-only restore."""
from __future__ import annotations

from contextlib import contextmanager
from base64 import b64decode, b64encode
from datetime import datetime
from hashlib import md5, sha256
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from src.ops.baidu_backup.capture import Changed, capture, excluded, fingerprint, group, open_source, source_fingerprint
from src.ops.baidu_backup.cli import main
from src.ops.baidu_backup.remote import Baidu, RemoteError
from src.ops.baidu_backup.restore import catalog, restore
from src.ops.baidu_backup.worker import Worker, weekly_slot


class Cloud(Baidu):
    root = '/backup'

    def __init__(self):
        self.objects: dict[str, tuple[dict, bytes]] = {}
        self.fail_commit = False

    def mkdir(self, path):
        return None

    def items(self, path):
        return (entry for name, (entry, _) in self.objects.items() if name.rpartition('/')[0] == path)

    def upload(self, local, path):
        contents = local.read_bytes()
        if path not in self.objects:
            self.objects[path] = ({'fs_id': len(self.objects) + 1, 'path': path, 'size': len(contents),
                                   'isdir': 0, 'md5': md5(contents, usedforsecurity=False).hexdigest()}, contents)
        return self.objects[path][0]

    def rpc(self, name, **values):
        if name == 'credential':
            return {'paths': [self.root], 'expires': '2040-01-01T00:00:00Z'}
        if name == 'quota':
            return {'total': 1000, 'used': 0}
        if name == 'hash':
            with ZipFile(values['local']) as archive:
                content = b64decode(values['hash']) + archive.read(values['member'])
            return {'state': b64encode(content).decode(), 'sha256': sha256(content).hexdigest()}
        assert name == 'meta'
        return {'list': [item for item, _ in self.objects.values() if item['fs_id'] in values['ids']]}

    @contextmanager
    def read(self, fsid, size):
        content = next(data for meta, data in self.objects.values() if meta['fs_id'] == fsid)
        assert len(content) == size
        yield io.BytesIO(content)

    def verify(self, local, path, info, *, readback):
        assert (info, local.read_bytes()) == self.objects[path]
        if self.fail_commit and '/commits/' in path:
            self.fail_commit = False
            raise RemoteError('simulated interruption after remote commit')


class BackupTest(unittest.TestCase):
    def test_installed_preview_cannot_select_local_archive(self):
        from src.ops.scheduling import backup_service

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = {key: str(root / key) for key in ('state', 'runtime', 'models', 'data')}
            for path in paths.values():
                Path(path).mkdir()
            for name in ('archive', 'archive_old'):
                directory = root / 'data' / name
                directory.mkdir()
                (directory / 'snapshot').write_bytes(b'test')
            worker = root / 'worker.pyz'
            with patch.object(backup_service, 'state_dir', return_value=root):
                worker.write_bytes(bytes.fromhex(backup_service.backup_targets()[worker]))
            config = root / 'worker.json'
            config.write_text(json.dumps(dict(paths, bridge=str(root / 'unused'))))
            for selection, count in (('data/archive', 0), ('data/archive_old', 1)):
                result = subprocess.run([sys.executable, '-I', str(worker), '--config', str(config),
                                         'preview', '--only', selection], capture_output=True, text=True, check=True)
                summary = json.loads(result.stdout)
                self.assertIn('data/archive', summary['excluded'])
                self.assertEqual((summary['files'], summary['source_bytes'], summary['gaps']), (count, 4 * count, 0))

    def test_only_root_data_archive_excluded_across_scans_and_legacy_queue(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = {key: str(root / key) for key in ('state', 'runtime', 'models', 'data')}
            for path in paths.values():
                Path(path).mkdir()
            archived = 'data/archive/v4/previous.feather'
            kept = {'data/archive_old/previous.feather', 'data/industry/archive/previous.feather',
                    'models/nn/reference/archive/readme'}
            for name in kept | {archived}:
                source = root / name
                source.parent.mkdir(parents=True)
                source.write_bytes(b'snapshot')
            self.assertTrue(excluded('data/archive'))
            self.assertTrue(excluded(archived))
            cloud = Cloud()
            worker = Worker(dict(paths, reserve_bytes=0), cloud)
            self.addCleanup(worker.db.close)
            worker.tick()
            self.assertEqual({row['path'] for row in worker.candidates()}, kept)

            # Resume with a directory and a retry candidate inventoried before the upgrade.
            with worker.db:
                worker.set('phase', 'scan')
                worker.db.execute("INSERT INTO directories VALUES ('data/archive/retired')")
                worker.db.execute('INSERT INTO inventory(path,bucket,fp,seen) VALUES (?,?,?,?)',
                                  (archived, group(archived), json.dumps(fingerprint((root / archived).stat())),
                                   worker.get('scan')))
            worker.tick()
            self.assertEqual(worker.status()['gaps'], 0)
            self.assertEqual(worker.status()['queued'], len(kept))
            self.assertEqual({row['path'] for row in worker.candidates()}, kept)
            for _ in range(12):
                worker.tick()
            self.assertEqual(worker.get('phase'), 'idle')
            self.assertEqual(set(catalog(cloud)['files']), kept)
            (root / archived).write_bytes(b'new snapshot')
            worker.start('weekly', weekly_slot(datetime.now().timestamp()))
            worker.tick()
            self.assertEqual(worker.status()['queued'], 0)
            self.assertFalse(worker.candidates())
            self.assertTrue((root / archived).exists())

    def test_old_pending_manifest_retries_exactly_then_new_scan_excludes_archive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = {key: str(root / key) for key in ('state', 'runtime', 'models', 'data')}
            for path in paths.values():
                Path(path).mkdir()
            cloud = Cloud()
            worker = Worker(dict(paths, reserve_bytes=0), cloud)
            self.addCleanup(worker.db.close)
            archived = 'data/archive/v4/old'
            worker.start('weekly', 'old')
            with worker.db:
                worker.set('pending', dict(seq=1, id='a' * 32, created_ns=1))
                worker.db.execute('INSERT INTO head VALUES (?, ?, ?)', (archived, 'fp', '{}'))
                worker.db.execute('INSERT INTO inventory(path,bucket,fp,seen) VALUES (?,?,?,?)',
                                  (archived, 'archive', 'fp', worker.get('scan')))
            worker.submit([], final=True)
            self.assertIn(archived, catalog(cloud)['files'])
            worker.start('weekly', 'new')
            with worker.db:
                worker.db.execute('UPDATE inventory SET seen=?', (worker.get('scan'),))
                worker.gap(archived + '-missing', 'Old read error')
            cloud.fail_commit = True
            with self.assertRaisesRegex(RemoteError, 'simulated interruption'):
                worker.submit([], final=True)
            worker.submit([], final=True)
            self.assertNotIn(archived, catalog(cloud)['files'])
            self.assertIn(archived, catalog(cloud, 1)['files'])
            self.assertFalse(worker.status()['gaps'])
            self.assertIsNone(worker.get('retry_scan_at'))
            self.assertFalse(worker.db.execute('SELECT path FROM inventory').fetchall())

    def test_packaged_backup_obeys_business_pause_even_without_credentials(self):
        from src.ops.scheduling import autofix_store, backup_service
        from src.ops.scheduling.task_pause import control

        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            state = base / 'backup'
            state.mkdir()
            (state / 'enabled').touch()
            pauses = base / 'autofix'
            autofix_store.initialize(pauses, base / 'checkout')
            control('pause-tasks', pauses, scope='business')
            with (patch.object(backup_service, 'state_dir', return_value=state),
                  patch.object(autofix_store, 'state_dir', return_value=pauses)):
                for path, content in backup_service.backup_targets().items():
                    path.write_bytes(bytes.fromhex(content))
            result = subprocess.run([sys.executable, '-I', str(state / 'worker.pyz'),
                                     '--config', str(state / 'worker.json'), 'tick'],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((state / 'worker.lock').exists())

            control('resume-tasks', pauses, scope='business')
            control('pause-tasks', pauses, scope='system')
            (state / 'target').write_text('/backup')
            with patch('src.ops.baidu_backup.cli._run', return_value=0) as run:
                self.assertEqual(main(['--config', str(state / 'worker.json'), 'tick']), 0)
            run.assert_called_once()

    def test_initial_catchup_and_weekly_deletion_restore_without_catalog(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            for name in ('data', 'models', 'state', 'runtime'):
                (base / name).mkdir()
            paths = {key: str(base / key) for key in ('state', 'runtime', 'models', 'data')}
            record = base / 'data' / 'daily.20261204.txt'
            record.write_bytes(b'before')
            interim = base / 'data' / 'Interim'
            interim.mkdir()
            (interim / 'skip').touch()
            other = base / 'data' / 'historical.20261203.txt'
            other.write_bytes(b'old')
            cloud = Cloud()
            worker = Worker(paths | {'reserve_bytes': 0}, cloud)
            try:
                worker.tick()
                other.write_bytes(b'revised')
                for _ in range(12):
                    worker.tick()
                snap = catalog(cloud)
                self.assertEqual(set(snap['files']), {'data/' + record.name, 'data/' + other.name})
                self.assertEqual(restore(cloud, snap['files'], base / 'restored'), 2)
                self.assertEqual((base / 'restored' / 'data' / other.name).read_bytes(), b'revised')
                record.unlink()
                with patch('src.ops.baidu_backup.worker.weekly_slot', return_value='2099-01-01'):
                    for _ in range(6):
                        worker.tick()
                self.assertEqual(list(catalog(cloud)['files']), ['data/' + other.name])
                self.assertEqual(len(catalog(cloud, snap['sequence'])['files']), 2)
                self.assertEqual(list(catalog(cloud, snap['sequence'], 'data/' + other.name)['files']), ['data/' + other.name])
                with self.assertRaisesRegex(RemoteError, 'does not exist'):
                    catalog(cloud, 900)
                marker = max(key for key in cloud.objects if '/commits/' in key)
                alias = marker.split('-')[0] + '-' + 'f' * 32 + '.json'
                meta, content = cloud.objects[marker]
                cloud.objects[alias] = (meta | {'path': alias}, content)
                with self.assertRaisesRegex(RemoteError, 'Duplicate'):
                    catalog(cloud)
                self.assertEqual(list(worker.spool.iterdir()), [])
            finally:
                worker.db.close()

    def test_rollback_invalidates_unfinished_inventory_before_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = {key: str(root / key) for key in ('state', 'runtime', 'models', 'data')}
            for path in config.values():
                Path(path).mkdir()
            cloud = Cloud()
            worker = Worker(dict(config, reserve_bytes=0), cloud)
            self.addCleanup(worker.db.close)
            path = root / 'data' / 'daily.20261204.txt'
            path.write_bytes(b'before')
            worker.tick()
            scan = worker.get('scan')
            path.write_bytes(b'after rollback')
            worker.config['rollback_generation'] = 'changed'
            worker.tick()
            self.assertNotEqual(worker.get('scan'), scan)
            self.assertIsNone(worker.get('runtime_base_point'))
            for _ in range(8):
                worker.tick()
            restore(cloud, catalog(cloud)['files'], root / 'recovered')
            self.assertEqual((root / 'recovered' / 'data' / path.name).read_bytes(), b'after rollback')

    def test_replaced_file_is_rejected_during_capture(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            path = base / 'file'
            path.write_bytes(b'expected')
            entry = {'path': 'data/file', 'offset': 0, 'length': 8,
                     'fingerprint': fingerprint(path.stat()), 'sqlite': False}
            path.write_bytes(b'replaced')
            with self.assertRaises(Changed):
                capture(base / 'test.zip', [entry], lambda _: path, lambda: None)

    def test_weekly_cutover(self):
        self.assertEqual(weekly_slot(datetime.fromisoformat('2026-12-06T02:59:59+08:00').timestamp()), '2026-11-29')
        self.assertEqual(weekly_slot(datetime.fromisoformat('2026-12-06T03:00:00+08:00').timestamp()), '2026-12-06')

    def test_split_file_and_remote_commit_retry(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            for name in ('data', 'models', 'state', 'runtime'):
                (base / name).mkdir()
            content = b'0123456789' * 4
            (base / 'data' / 'large').write_bytes(content)
            config = {key: str(base / key) for key in ('state', 'runtime', 'models', 'data')} | {'reserve_bytes': 0}
            cloud = Cloud()
            with patch('src.ops.baidu_backup.worker.PART', 16):
                worker = Worker(config, cloud)
                worker.tick()
                worker.tick()
                cloud.fail_commit = True
                with self.assertRaises(RemoteError):
                    worker.tick()
                self.assertEqual(catalog(cloud)['files'], {})
                worker.db.close()
                worker = Worker(config, cloud)
                try:
                    worker.tick()
                    worker.start('retry', weekly_slot(datetime.now().timestamp()))
                    for _ in range(14):
                        worker.tick()
                    snapshot = catalog(cloud)
                    version = snapshot['files']['data/large']
                    self.assertEqual(len(version['parts']), 3)
                    self.assertEqual(version['file_sha256'], sha256(content).hexdigest())
                    self.assertEqual(restore(cloud, snapshot['files'], base / 'restore'), 1)
                    self.assertEqual((base / 'restore/data/large').read_bytes(), content)
                finally:
                    worker.db.close()

    def test_disabled_tick_never_contacts_cloud_or_opens_sources(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base / 'worker.json'
            path.write_text(json.dumps({'state': tmp}))
            with patch.object(Baidu, 'rpc', side_effect=AssertionError('remote called')):
                self.assertEqual(main(['--config', str(path), 'tick']), 0)
            self.assertEqual(list(base.iterdir()), [path])

    def test_optional_oauth_paths_require_readable_target_before_writes(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            paths = {key: str(base / key) for key in ('data', 'models', 'state', 'runtime')}
            for path in paths.values():
                Path(path).mkdir()
            cloud = Cloud()
            cloud.root = '/trial/sample'
            worker = Worker(paths | {'reserve_bytes': 0, 'only': ['data/trial']}, cloud)
            try:
                with patch.object(cloud, 'rpc', return_value={'paths': None}), \
                        patch.object(cloud, 'items', side_effect=RemoteError('denied')) as probe, \
                        patch.object(cloud, 'mkdir') as mkdir:
                    with self.assertRaisesRegex(RemoteError, 'denied'):
                        worker.tick()
                    probe.assert_called_once_with('/trial')
                    mkdir.assert_not_called()
                with patch.object(cloud, 'rpc', return_value={'paths': ['/another']}), patch.object(cloud, 'items') as probe:
                    with self.assertRaisesRegex(RemoteError, 'outside'):
                        worker.tick()
                    probe.assert_not_called()
            finally:
                worker.db.close()

    def test_scope_change_and_unstable_directory_preserve_last_version(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            paths = {key: str(base / key) for key in ('data', 'models', 'state', 'runtime')}
            for path in paths.values():
                Path(path).mkdir()
            source = base / 'data' / 'old'
            source.write_bytes(b'original')
            config = paths | {'reserve_bytes': 0, 'only': ['data/old']}
            cloud = Cloud()
            worker = Worker(config, cloud)
            try:
                for _ in range(8):
                    worker.tick()
                worker.config['only'] = ['data/other']
                with self.assertRaisesRegex(RemoteError, 'scope changed'):
                    worker.tick()
                self.assertEqual(list(catalog(cloud)['files']), ['data/old'])
                worker.config['only'] = ['data/old']
                worker.start('weekly', weekly_slot(datetime.now().timestamp()))

                def replace_during_scan(path, info):
                    if path == source:
                        source.rename(source.with_name('recomputed'))
                    return source_fingerprint(path, info)

                with patch('src.ops.baidu_backup.worker.source_fingerprint', side_effect=replace_during_scan):
                    worker.tick()
                cloud.fail_commit = True
                with self.assertRaises(RemoteError):
                    worker.tick()
                with patch.object(worker, 'pack', side_effect=AssertionError('pending commit must replay')):
                    worker.tick()
                snapshot = catalog(cloud)
                self.assertIn('data', snapshot['gaps'])
                self.assertIn('data/old', snapshot['files'])
            finally:
                worker.db.close()

    def test_model_node_requires_matching_provenance(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            model = base / 'models' / 'nn' / 'small'
            path = model / 'archive' / '0' / '20260101' / 'best' / 'state_dict.pt'
            path.parent.mkdir(parents=True)
            content = b'weight'
            path.write_bytes(content)
            nested = (path.parent / 'aux' / 'info').relative_to(base).as_posix()
            self.assertFalse(excluded(nested))
            self.assertEqual(group(nested), path.parent.relative_to(base).as_posix())
            entry = {'path': path.relative_to(base).as_posix(), 'offset': 0, 'length': len(content),
                     'fingerprint': fingerprint(path.stat()), 'sqlite': False}
            with self.assertRaises(Changed):
                capture(base / 'absent.zip', [entry], lambda key: base / key, lambda: None)
            manifest = model / 'metadata' / 'model_manifest.json'
            manifest.parent.mkdir()
            for label, weights in [('wrong', {'state_dict.pt': 'pending'}),
                                   ('matched', {'state_dict.pt': sha256(content).hexdigest()})]:
                manifest.write_text(json.dumps({'0:20260101:best': {'weights': weights}}))
                if label == 'wrong':
                    with self.assertRaises(Changed):
                        capture(base / 'bad.zip', [entry], lambda key: base / key, lambda: None)
                else:
                    result = capture(base / 'good.zip', [entry], lambda key: base / key, lambda: None)
                    self.assertEqual(result[0]['sha256'], weights['state_dict.pt'])

    def backup_fixture(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()
        paths = {key: str(base / key) for key in ('data', 'models', 'state', 'runtime')}
        for path in paths.values():
            Path(path).mkdir()
        cloud = Cloud()
        worker = Worker(paths | {'reserve_bytes': 0}, cloud)
        self.addCleanup(worker.db.close)
        return base, worker, cloud

    def test_node_updates_deletions_and_recovery_points(self):
        base, worker, cloud = self.backup_fixture()
        model = base / 'models/boost/example'
        node = model / 'archive/0/20260101/best'
        node.mkdir(parents=True)
        weights = node / 'boost_dict.pt'
        head = node / 'boost_head.pt'
        weights.write_bytes(b'weights')
        head.write_bytes(b'head')
        manifest = model / 'metadata/model_manifest.json'
        manifest.parent.mkdir()

        def register():
            hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in node.iterdir()}
            manifest.write_text(json.dumps({'0:20260101:best': {'weights': hashes}} if hashes else {}))

        def settle():
            for _ in range(10):
                worker.tick()

        def scan():
            worker.start('weekly', weekly_slot(datetime.now().timestamp()))
            settle()

        register()
        settle()
        prefix = node.relative_to(base).as_posix()
        weights.write_bytes(b'new weights')
        register()
        scan()
        complete = catalog(cloud, prefix=prefix)
        self.assertEqual(restore(cloud, complete['files'], base / 'restored'), 2)
        self.assertEqual((base / 'restored' / prefix / weights.name).read_bytes(), b'new weights')
        self.assertEqual((base / 'restored' / prefix / head.name).read_bytes(), b'head')

        head.unlink()
        scan()
        incomplete = catalog(cloud, prefix=prefix)
        self.assertEqual(incomplete['files'], complete['files'])
        self.assertIn(prefix + '/' + head.name, incomplete['gaps'])
        weights.write_bytes(b'latest')
        register()
        scan()
        for seq in range(incomplete['sequence'] + 1, catalog(cloud)['sequence'] + 1):
            files = catalog(cloud, seq, prefix)['files']
            updated = files[prefix + '/' + weights.name]['file_sha256'] == sha256(b'latest').hexdigest()
            self.assertEqual(prefix + '/' + head.name in files, not updated)
        self.assertEqual(list(catalog(cloud, prefix=prefix)['files']), [prefix + '/' + weights.name])

        weights.unlink()
        scan()
        self.assertIn(prefix, catalog(cloud)['gaps'])
        self.assertIn(prefix + '/' + weights.name, catalog(cloud)['files'])
        register()
        scan()
        self.assertEqual(catalog(cloud, prefix=prefix)['files'], {})
        self.assertEqual(len(catalog(cloud, complete['sequence'], prefix)['files']), 2)

    def test_unreadable_later_member_only_defers_its_own_path(self):
        base, worker, cloud = self.backup_fixture()
        for name in ('aaa', 'bbb', 'ccc'):
            (base / 'data' / name).write_bytes(name.encode())

        @contextmanager
        def read(path):
            if path.name == 'bbb':
                raise PermissionError('temporarily unreadable')
            with open_source(path) as stream:
                yield stream

        with patch('src.ops.baidu_backup.capture.open_source', side_effect=read):
            for _ in range(10):
                worker.tick()
        snapshot = catalog(cloud)
        self.assertEqual(set(snapshot['gaps']), {'data/bbb'})
        self.assertEqual(set(snapshot['files']), {'data/aaa', 'data/ccc'})
        worker.start('retry', weekly_slot(datetime.now().timestamp()))
        for _ in range(8):
            worker.tick()
        self.assertIn('data/bbb', catalog(cloud)['files'])
        self.assertFalse(catalog(cloud)['gaps'])

    def test_corrupt_readback_keeps_local_archive_and_blocks_publication(self):
        class VerifyingCloud(Cloud):
            verify = Baidu.verify

        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            paths = {key: str(base / key) for key in ('data', 'models', 'state', 'runtime')}
            for path in paths.values():
                Path(path).mkdir()
            (base / 'data' / 'record').write_bytes(b'a small sample')
            cloud = VerifyingCloud()
            worker = Worker(paths | {'reserve_bytes': 0}, cloud)
            try:
                worker.tick()
                worker.tick()
                remote = next(path for path in cloud.objects if '/objects/' in path)
                meta, original = cloud.objects[remote]
                cloud.objects[remote] = (meta, b'x' * len(original))
                with self.assertRaisesRegex(RemoteError, 'checksum mismatch'):
                    worker.tick()
                self.assertEqual(worker.status()['packs'], 1)
                self.assertFalse(any('/commits/' in name for name in cloud.objects))
                cloud.objects[remote] = (meta, original)
                worker.tick()
                self.assertEqual(worker.status()['packs'], 0)
                self.assertIn('data/record', catalog(cloud)['files'])
            finally:
                worker.db.close()
