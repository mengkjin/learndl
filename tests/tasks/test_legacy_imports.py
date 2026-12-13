"""Verify that old task-service imports share the migrated module state."""
from importlib import import_module
import unittest
from unittest.mock import patch


class LegacyImportTest(unittest.TestCase):
    def test_task_database_uses_one_module_under_both_import_paths(self):
        task_store = import_module("src.tasks.task")
        old_store = import_module("src.api.util.backend.task")
        self.assertIs(old_store, task_store)
        with patch.object(old_store, "TaskDatabase") as database:
            self.assertIs(task_store.TaskDatabase, database)

    def test_script_runner_and_update_records_use_one_implementation(self):
        for legacy, target in (
            ("src.api.util.backend.script", "src.tasks.script"),
            ("src.api.util.backend.recorder", "src.tasks.recorder"),
            ("src.api.util.wrapper", "src.workflows.update_records"),
        ):
            with self.subTest(legacy=legacy):
                self.assertIs(import_module(legacy), import_module(target))
