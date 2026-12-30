"""Exercise isolated CUDA checks, durable alerts and helper dispatch."""
from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

__all__ = ['SchedulerIsolationTest']


class SchedulerIsolationTest(TestCase):
    def test_training_cuda_uses_only_the_probe_and_admission_policy(self):
        subprocess.run([sys.executable, '-c', """
import sys
from unittest.mock import patch
from src.ops.scheduling import cuda_admission, cuda_probe
from src.proj.util.script.result import TrainingCudaUnavailable

with patch.object(cuda_probe, 'probe', side_effect=[(True, ''), (False, 'driver'), (None, 'timeout')]) as probe:
    with patch.object(cuda_admission.MACHINE, 'cuda_server', False):
        cuda_admission.require_training_cuda()
        probe.assert_not_called()
    with patch.object(cuda_admission.MACHINE, 'cuda_server', True):
        cuda_admission.require_training_cuda()
        for detail in ('CUDA unavailable', 'CUDA probe unavailable'):
            try:
                cuda_admission.require_training_cuda()
            except TrainingCudaUnavailable as exc:
                assert detail in str(exc), exc
            else:
                raise AssertionError('failed probe was admitted')
    assert probe.call_count == 3
unexpected = {name for name in sys.modules if name.startswith('src.ops.')} - {
    'src.ops.scheduling', 'src.ops.scheduling.cuda_admission', 'src.ops.scheduling.cuda_probe'
}
assert not unexpected, unexpected
"""], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)

    def test_job_inventory_and_notice_queue_do_not_import_workers(self):
        subprocess.run([sys.executable, '-c', """
import sys
from src.ops.scheduling import auxiliary, watchdog_notices
assert 'remote_monitor' in auxiliary.NAMES
assert not {'src.ops.tasks.remote', 'src.ops.watchdog', 'src.ops.scheduling.auxiliary_jobs',
            'src.ops.scheduling.watchdog_delivery', 'src.ops.scheduling.cuda_health'}.intersection(sys.modules)
"""], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)

    def test_original_helper_command_passes_job_and_exit_status(self):
        subprocess.run([sys.executable, '-c', """
import runpy
import sys
from unittest.mock import patch
sys.argv = ['auxiliary', 'remote_monitor']
with patch('src.ops.scheduling.auxiliary_jobs.worker', return_value=3) as worker:
    try:
        runpy.run_module('src.ops.scheduling.auxiliary', run_name='__main__')
    except SystemExit as exc:
        assert exc.code == 3, exc
    else:
        raise AssertionError('helper did not propagate its exit status')
    worker.assert_called_once_with('remote_monitor')
"""], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)

    def test_legacy_cuda_notice_retries_with_same_identity(self):
        from src.ops.scheduling import config, cuda_health

        with TemporaryDirectory() as directory, patch.object(config, 'runtime_dir', return_value=Path(directory)):
            path = Path(directory) / 'watchdog-notices.sqlite'
            db = sqlite3.connect(path)
            try:
                with db:
                    db.execute('CREATE TABLE cuda_events (id TEXT PRIMARY KEY, failed INTEGER NOT NULL, '
                               'detail TEXT NOT NULL, observed TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0)')
                    db.execute("INSERT INTO cuda_events VALUES ('before',1,'driver','2026-01-01',1)")
                    db.execute("INSERT INTO cuda_events VALUES ('after',0,'','2026-01-02',0)")
                sender = Mock(side_effect=[False, True])
                self.assertFalse(cuda_health.deliver(sender))
                self.assertTrue(cuda_health.deliver(sender))
                self.assertTrue(cuda_health.deliver(sender))
                self.assertEqual([call.kwargs['delivery_id'] for call in sender.call_args_list],
                                 ['cuda:after', 'cuda:after'])
                self.assertEqual(db.execute('SELECT SUM(sent) FROM cuda_events').fetchone(), (2,))
            finally:
                db.close()
