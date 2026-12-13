"""Verify that old task-service imports share the migrated module state."""
from importlib import import_module
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class LegacyImportTest(unittest.TestCase):
    def test_task_database_uses_one_module_under_both_import_paths(self):
        task_store = import_module("src.tasks.task")
        old_store = import_module("src.api.util.backend.task")
        self.assertIs(old_store, task_store)
        with patch.object(old_store, "TaskDatabase") as database:
            self.assertIs(task_store.TaskDatabase, database)

    def test_legacy_package_import_binds_submodules(self):
        from src.api.util import backend

        for module in ("task", "script", "recorder"):
            self.assertIs(getattr(backend, module), import_module(f"src.tasks.{module}"))

    def test_script_page_rebuilds_with_current_runner_after_upgrade(self):
        from src.api.interactive.ui import page
        from src.api.interactive.ui.session_control import SessionControl
        from src.tasks.script import ScriptRunner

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

    def test_script_runner_and_update_records_use_one_implementation(self):
        for legacy, target in (
            ("src.api.util.backend.script", "src.tasks.script"),
            ("src.api.util.backend.recorder", "src.tasks.recorder"),
            ("src.api.util.wrapper", "src.workflows.update_records"),
        ):
            with self.subTest(legacy=legacy):
                self.assertIs(import_module(legacy), import_module(target))
