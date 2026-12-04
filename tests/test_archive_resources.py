"""Verify process accounting for Project Archive's resource panel."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from src.api.learndl_monitor.archive import resources

__all__ = []


class ArchiveResourcesTest(unittest.TestCase):
    def test_accounts_for_children_once_and_checks_process_identity(self):
        processes = {}
        for pid, amount in ((10, 10), (11, 20), (20, 40), (21, 80), (30, 160)):
            processes[pid] = MagicMock(
                pid=pid,
                create_time=lambda: 1.,
                children=MagicMock(return_value=[]),
                memory_info=lambda value=amount: SimpleNamespace(rss=value),
                is_running=lambda: True,
            )
            processes[pid].cpu_times.side_effect = [
                SimpleNamespace(user=1., system=0.),
                SimpleNamespace(user=1.25, system=0.),
            ]
        processes[10].children.return_value = [processes[11], processes[20]]
        processes[20].children.return_value = [processes[21]]
        clock = 0.

        def advance(seconds):
            nonlocal clock
            clock += seconds

        with (
            patch.object(resources.psutil, 'Process', side_effect=processes.__getitem__),
            patch.object(resources.time, 'monotonic', side_effect=lambda: clock),
            patch.object(resources.time, 'sleep', side_effect=advance),
        ):
            usage = resources.sample_service_usage([
                resources.ServiceProcess('experiments', 10, 1.),
                resources.ServiceProcess('tasks', 20, 1.),
                resources.ServiceProcess('mail_archive', 30, 2.),
            ], interval=.5)
        self.assertEqual([(row.service, row.rss_bytes, row.cpu_percent, row.process_count) for row in usage],
                         [('experiments', 30, 100., 2), ('tasks', 120, 100., 2)])
        processes[30].cpu_times.assert_not_called()


if __name__ == '__main__':
    unittest.main()
