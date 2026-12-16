"""Process discovery distinguishes tasks that share a script and a start second."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import psutil

from src.ops.tasks.discovery import ProcessDiscovery


class ProcessDiscoveryTest(unittest.TestCase):
    def test_exact_id_matches_arguments_and_environment(self):
        base = 'sample.py@123'
        args = ['python3', '-m', 'src.shared.python_script', 'sample.py']
        commands = {
            41: (args + ['--task_id', base], {}),
            42: (args + [f'--task_id={base}@2'], {'TASK_ID': base}),
            43: (args, {'TASK_ID': f'{base}@3'}),
            44: (args + ['--note', f'Continue {base} later'], {}),
            45: (args + ['--task_id', base + '4'], {}),
            46: (args + ['--task-id', base + '@4'], {}),
        }
        processes = [
            SimpleNamespace(info={
                'pid': pid, 'name': 'python3', 'cmdline': argv,
                'environ': env, 'create_time': float(pid),
            }) for pid, (argv, env) in commands.items()
        ]
        with (patch.object(ProcessDiscovery, 'get_psutil', return_value=psutil),
              patch.object(psutil, 'process_iter', return_value=processes),
              patch.object(psutil, 'Process', return_value=SimpleNamespace(ppid=lambda: 0))):
            for task_id, pid in (
                (base, 41), (f'{base}@2', 42), (f'{base}@3', 43),
                (f'{base}4', 45), (f'{base}@4', 46),
            ):
                with self.subTest(task_id=task_id):
                    self.assertEqual(ProcessDiscovery.find_running_instances(task_id=task_id), [pid])
