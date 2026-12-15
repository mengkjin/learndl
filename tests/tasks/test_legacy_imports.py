"""Check the remaining legacy production and release patch imports."""
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class LegacyImportTest(unittest.TestCase):
    def test_deployed_imports_use_the_current_module_objects(self):
        for module in (
            'watchdog', 'version_patch', 'scheduling.runtime', 'scheduling.maintenance_gate',
            'artifact_exchange.core', 'artifact_exchange.research', 'artifact_exchange.mail_spool',
            'scheduling.training_maintenance', 'scheduling.model_update_health', 'scheduling.cuda_health',
            'scheduling.backup_service', 'scheduling.task_pause', 'patch_services', 'maintenance_work',
            'maintenance_nights',
        ):
            with self.subTest(module=module):
                self.assertIs(import_module(f'src.automation.{module}'), import_module(f'src.ops.{module}'))

        self.assertIs(import_module('src.api.calls.launcher'), import_module('src.api.cli.launcher'))

    def test_worktree_transition_packages_are_removed(self):
        for package, module in (('src.tasks', 'task'), ('src.workflows', 'rollback')):
            with self.subTest(package=package):
                spec = find_spec(package)
                if spec is not None:
                    # An existing checkout can retain an empty namespace with bytecode caches.
                    self.assertIsNone(spec.loader)
                    self.assertIsNone(find_spec(f'{package}.{module}'))

    def test_task_facade_shares_database_and_queue_implementations(self):
        from src.ops.tasks import TaskDatabase, TaskItem, TaskQueue
        from src.ops.tasks import database, item, queue, task

        self.assertIs(task.TaskDatabase, database.TaskDatabase)
        self.assertIs(task.TaskItem, item.TaskItem)
        self.assertIs(task.TaskQueue, queue.TaskQueue)
        self.assertIs(TaskDatabase, database.TaskDatabase)
        self.assertIs(TaskItem, item.TaskItem)
        self.assertIs(TaskQueue, queue.TaskQueue)

    def test_script_page_rebuilds_with_current_runner_after_upgrade(self):
        from src.api.interactive.ui import page
        from src.api.interactive.ui.session_control import SessionControl
        from src.ops.tasks.script import ScriptRunner

        key = "1_autorun/3_rollback_update.py"
        current = ScriptRunner.from_key(key)
        self.assertIsNotNone(current)
        old = SimpleNamespace(script_key=key)
        control = object.__new__(SessionControl)
        setattr(control, "script_runners", {key: old})
        state = {"app_script_pages": {key: {"runner": old, "page": "old"}}}
        with (patch.object(page, "SC", control), patch.object(page.st, "session_state", state),
              patch.object(page.st, "Page", return_value="new"), patch.object(ScriptRunner, "from_key", return_value=current)):
            self.assertIs(page.get_page(key)["runner"], current)
            self.assertEqual(page.get_page(key)["page"], "new")
