"""Check the production import boundary and preserved task interfaces."""
from importlib import import_module
from importlib.machinery import all_suffixes
from importlib.util import find_spec
from pathlib import Path
import unittest


class LegacyImportTest(unittest.TestCase):
    def test_removed_ops_compatibility_package_has_no_loadable_modules(self):
        # Git leaves ignored caches behind on upgrades. An empty namespace
        # is harmless, but a package initializer or any old module is not.
        spec = find_spec('src.automation')
        if spec is not None:
            self.assertIsNone(spec.origin)
            for root in spec.submodule_search_locations or ():
                modules = [path for path in Path(root).rglob('*') if path.is_file()
                           and '__pycache__' not in path.parts and path.suffix in all_suffixes()]
                self.assertEqual(modules, [])
        with self.assertRaises(ModuleNotFoundError):
            import_module('src.automation.watchdog')
        self.assertIsNotNone(import_module('src.api.cli.launcher').DirectCallHub)

    def test_legacy_app_imports_cannot_be_used(self):
        for name in (
            'src.api.calls.launcher', 'src.api.calls.__main__', 'src.api.task_monitor.resources',
            'src.api.util.contract', 'src.api.util.st_frontend.param_input',
            'src.api.interactive.util.session_control', 'src.ops.version_autofix',
        ):
            with self.subTest(name=name), self.assertRaises(ModuleNotFoundError):
                import_module(name)

    def test_old_research_imports_are_removed_with_canonical_exports_available(self):
        for name, export in (
            ('src.data.containers', 'DataBlock'), ('src.res.factor.core', 'StockFactor'),
            ('src.res.trading.trade_suggestion', '__all__'),
        ):
            self.assertTrue(hasattr(import_module(name), export))
        self.assertFalse(hasattr(import_module('src.data'), 'classes'))
        for name in ('src.data.util.classes.data_block', 'src.res.factor.util.classes.stock_factor',
                     'src.res.trading.util.trade_suggestion'):
            with self.subTest(name=name), self.assertRaises(ModuleNotFoundError):
                import_module(name)

    def test_model_runtime_has_no_legacy_module_aliases(self):
        for name, export in (
            ('src.res.model.core.batch', 'BatchOutput'),
            ('src.res.model.config.config', 'ModelConfig'),
            ('src.res.model.storage.checkpoint', 'Checkpoint'),
        ):
            self.assertTrue(hasattr(import_module(name), export))
        for name in ('src.res.model.util.config.config', 'src.res.model.util.storage.checkpoint',
                     'src.res.model.runtime.config.config', 'src.res.model.model_module.application.trainer',
                     'src.res.general_model', 'src.res.model_names', 'src.res.experiment_instances',
                     'src.data.update.custom.st', 'src.res.factor.core.classes.alpha_model'):
            with self.subTest(name=name), self.assertRaises(ModuleNotFoundError):
                import_module(name)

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

    def test_retired_workbench_and_manual_worklist_are_gone(self):
        from src.api.cli import research
        from src.ops.launcher import launch_command
        from src.proj import PATH

        self.assertFalse(hasattr(research, 'CarryOutScheduleWorkList'))
        self.assertFalse((PATH.scpt / '.core' / '0.run_api_endpoint.py').exists())
        with self.assertRaises(ModuleNotFoundError):
            import_module('src.api.interactive.launch')
        with self.assertRaises(KeyError):
            launch_command(PATH.main, 'streamlit')
