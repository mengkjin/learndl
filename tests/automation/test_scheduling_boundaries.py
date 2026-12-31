"""Verify continuity of the idle queue lock and installation files across worker versions."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

import portalocker

from src.ops.scheduling import idle_queue, install_impact, install_request

__all__ = ['SchedulingBoundariesTest']


class SchedulingBoundariesTest(unittest.TestCase):
    def test_pre_split_runtime_can_finish_with_cached_activity_module(self):
        subprocess.run([sys.executable, '-B', '-c', """
from src.shared import model_update_activity as activity
vars(activity).pop('has_model_update_identity', None)
from src.ops.scheduling.idle_worklist import settings
from src.ops.scheduling.idle_queue import settings as queue_settings
from src.ops.scheduling.model_update_notifications import enabled_for
from src.ops.scheduling.run_store import has_model_update_identity
assert settings is queue_settings
assert enabled_for is has_model_update_identity
run = dict(owner='idle_worklist', task_kind=activity.MODEL_UPDATE)
assert not enabled_for(run)
assert enabled_for(dict(run, model_update_work_id='present'))
"""], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(idle_queue, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(install_request, 'directory', return_value=self.root))

    def test_queue_lock_excludes_original_worker(self):
        path = self.root / 'idle_queue.lock'
        with portalocker.Lock(str(path), timeout=0), self.assertRaises(portalocker.LockException):
            with idle_queue.queue_lock():
                self.fail('The old worker still owns this queue')
        with idle_queue.queue_lock():
            subprocess.run([sys.executable, '-B', '-c', """
import sys
import portalocker
try:
    with portalocker.Lock(sys.argv[1], timeout=0):
        raise AssertionError('Legacy worker entered an occupied queue')
except portalocker.LockException:
    pass
""", str(path)], check=True, timeout=15)
        with portalocker.Lock(str(path), timeout=0):
            self.assertTrue(path.is_file())

    def test_interrupted_installation_pointer_keeps_previous_snapshot(self):
        previous = {'id': 'old', 'phase': 'waiting', 'host': '验证'}
        current = self.root / 'current.json'
        current.write_text(json.dumps(previous, indent=2))
        old_bytes = current.read_bytes()
        next_row = dict(previous, id='new')
        replace = os.replace

        def interrupt(source, target):
            if Path(target) == current:
                raise OSError('interrupted at pointer publication')
            replace(source, target)

        with patch('src.shared.file_ops.os.replace', side_effect=interrupt), self.assertRaises(OSError):
            install_request.save(next_row)
        self.assertEqual(current.read_bytes(), old_bytes)
        self.assertEqual(install_request.current(), previous)
        self.assertEqual({p.name for p in self.root.iterdir()}, {'current.json', 'new.json'})
        install_request.save(next_row)
        self.assertEqual(install_request.current(), next_row)
        self.assertEqual(json.loads((self.root / 'new.json').read_text()), next_row)

    def test_install_writers_use_separate_staging_files(self):
        # Race only publication of the common pointer, independent of scheduler admission.
        target = self.root / 'current.json'
        barrier = Barrier(2, timeout=10)
        replace = os.replace

        def publish(source, destination):
            if Path(destination) == target:
                barrier.wait()
            replace(source, destination)

        rows = [dict(id=key, phase='waiting', changes=[key] * 20) for key in ('a', 'b')]
        with patch('src.shared.file_ops.os.replace', side_effect=publish), ThreadPoolExecutor(2) as pool:
            list(pool.map(install_request.save, rows))
        self.assertIn(install_request.current(), rows)
        for row in rows:
            self.assertEqual(json.loads((self.root / f'{row["id"]}.json').read_text()), row)
        self.assertEqual(len(list(self.root.iterdir())), 3)

    def test_old_generation_is_reused_without_reencoding(self):
        config = {'host': '测试', 'watchdog': {'jobs': {'idle_worklist': {'enabled': True}}}}
        folder = self.root / 'generations'
        folder.mkdir()
        old = folder / (install_impact.generation(config) + '.json')
        old.write_text(json.dumps(config, indent=2))
        original = old.read_bytes()
        install_impact.publish(self.root, config)
        self.assertEqual(old.read_bytes(), original)
        self.assertEqual((self.root / 'installed.json').resolve(), old)
        with patch.object(idle_queue, 'installed_config', return_value=config):
            self.assertEqual(idle_queue.settings(), {'enabled': True})
