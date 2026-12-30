"""Keep data kernels and shared services independent of their callers."""
import ast
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[2]


def imported_modules(path: Path, node: ast.AST, *, root: Path = ROOT) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    if not node.level:
        return [node.module] if node.module else []
    package = path.relative_to(root).parent.parts
    prefix = package[:len(package) - node.level + 1]
    if node.module:
        return ['.'.join((*prefix, node.module))]
    return ['.'.join((*prefix, alias.name)) for alias in node.names]


def runtime_imports(tree: ast.AST, *, top_level: bool = False):
    """Walk imports that can run on module import or in normal production calls."""
    if isinstance(tree, ast.If):
        guard = ast.unparse(tree.test).replace('"', "'")
        if guard in ("TYPE_CHECKING", "typing.TYPE_CHECKING",
                     "__name__ == '__main__'", "'__main__' == __name__"):
            for child in tree.orelse:
                yield from runtime_imports(child, top_level=top_level)
            return
    if isinstance(tree, (ast.Import, ast.ImportFrom)):
        yield tree
    if top_level and isinstance(tree, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        return
    for child in ast.iter_child_nodes(tree):
        yield from runtime_imports(child, top_level=top_level)


class PackageBoundaryTest(unittest.TestCase):
    def assert_dependency_directions(self, root: Path):
        rules = [
            ('src/data/preprocess', ('src.data.maintenance',)),
            ('src/data/util/prices', ('src.data.loader', 'src.data.preprocess', 'src.data.update')),
            ('src/ops/artifact_exchange', ('src.res.experimental.rl',)),
            ('src/shared', ('src.proj', 'src.data', 'src.res', 'src.ops', 'src.api')),
            ('src/ops', ('src.api',)),
            ('src/api/pkgs', ('src.api.cli',)),
            ('src/api/interaction', ('src.api.cli', 'src.api.pkgs')),
            ('src/api/learndl_monitor', ('src.api.cli', 'src.api.task_monitor')),
            ('src/api/task_monitor', ('src.api.cli', 'src.api.learndl_monitor')),
            ('src/api/web', ('src.api.cli', 'src.api.learndl_monitor', 'src.api.task_monitor')),
            ('src/data', ('src.ops', 'src.api', 'src.res')),
            ('src/proj', ('src.api', 'src.ops', 'src.res', 'src.data')),
        ]
        violations = []
        for directory, forbidden in rules:
            for path in (root / directory).rglob('*.py'):
                for node in ast.walk(ast.parse(path.read_text())):
                    if not isinstance(node, (ast.Import, ast.ImportFrom)):
                        continue
                    names = imported_modules(path, node, root=root)
                    if isinstance(node, ast.ImportFrom) and node.module:
                        # Also catch "from src import api" and package-relative equivalents.
                        names.extend(f'{base}.{alias.name}' for base in tuple(names)
                                     for alias in node.names if base in ('src', 'src.api'))
                    for name in names:
                        if any(name == prefix or name.startswith(f'{prefix}.') for prefix in forbidden):
                            violations.append((path.relative_to(root).as_posix(), node.lineno, name))
        if violations:
            details = '\n'.join(f'{path}:{line} imports {name}' for path, line, name in sorted(violations))
            self.fail(f'{len(violations)} forbidden dependencies\n{details}')

    def test_data_and_delivery_dependency_directions(self):
        self.assert_dependency_directions(ROOT)

    def test_multiple_dependency_violations_are_reported_together(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shared = root / 'src/shared'
            shared.mkdir(parents=True)
            (shared / 'b.py').write_text('from src.data import sample\n')
            (shared / 'a.py').write_text('import src.api, src.res\nimport src.proj\n')
            operations = root / 'src/ops'
            operations.mkdir()
            (operations / 'job.py').write_text('def start():\n    from src import api\n')
            with self.assertRaises(AssertionError) as error:
                self.assert_dependency_directions(root)
            self.assertEqual(str(error.exception).splitlines(), [
                '5 forbidden dependencies',
                'src/ops/job.py:2 imports src.api',
                'src/shared/a.py:1 imports src.api',
                'src/shared/a.py:1 imports src.res',
                'src/shared/a.py:2 imports src.proj',
                'src/shared/b.py:1 imports src.data',
            ])

    def test_relative_imports_resolve_within_the_repository(self):
        source = ROOT / 'src/data/preprocess/fixture.py'
        code = 'from ...ops import maintenance_stages\nfrom ... import api\nfrom . import core'
        modules = [name for node in ast.parse(code).body for name in imported_modules(source, node)]
        self.assertEqual(modules, ['src.ops', 'src.api', 'src.data.preprocess.core'])

    def test_research_does_not_import_api(self):
        for path in (ROOT / 'src/res').rglob('*.py'):
            for node in runtime_imports(ast.parse(path.read_bytes())):
                for name in imported_modules(path, node):
                    self.assertFalse(name == 'src.api' or name.startswith('src.api.'),
                                     f'{path.relative_to(ROOT)} imports {name}')

    def test_operational_metadata_does_not_load_execution_modules(self):
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from src.ops.scheduling import idle_queue, install_impact, install_request, maintenance_notice
from src.ops.remote_operations import paths, reports
from src.ops.tasks import ScriptHeader, ScriptParamInput, param_schema, script_header
assert ScriptHeader is script_header.ScriptHeader
assert ScriptParamInput is script_header.ScriptParamInput
assert reports.receipt_database is paths.receipt_database
for name in (
    'src.ops.remote_operations.service', 'src.ops.tasks.script', 'src.ops.scheduling.idle_worklist',
    'src.ops.scheduling.installer', 'src.ops.scheduling.git_update', 'src.ops.watchdog',
):
    assert name not in sys.modules, name
"""], cwd=ROOT, check=True, timeout=30)

    def test_console_and_maintenance_queries_do_not_load_workers(self):
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from src.api.learndl_monitor import artifact_library, auto_restart, upgrades
from src.ops import patch_admission
from src.ops.scheduling import desktop_status, maintenance_activity, maintenance_gate, run_store

with TemporaryDirectory() as folder:
    directory = Path(folder) / 'absent'
    assert not patch_admission.has_code_lease()
    assert desktop_status.read_progress(directory) == {}
    assert run_store.active_runs(directory / 'runs.sqlite') == []
    assert not directory.exists()

for name in (
    'src.api.learndl_monitor.experiments', 'src.api.cli', 'src.ops.version_patch',
    'src.ops.scheduling.desktop_upgrade', 'src.ops.scheduling.git_update',
    'src.ops.scheduling.data_maintenance', 'src.ops.scheduling.runtime',
):
    assert name not in sys.modules, name
"""], cwd=ROOT, check=True, timeout=30)

    def test_patch_snapshot_and_workers_run_without_ui(self):
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from src.ops.tasks import patch_progress
from src.ops import patch_ledger
with TemporaryDirectory() as folder:
    runtime = Path(folder) / 'runtime'
    assert patch_progress.snapshot(Path(folder), runtime) is None
    assert not runtime.exists()
assert 'src.ops.version_patch' not in sys.modules
from src.ops import version_patch, watchdog, patch_services
from src.ops.scheduling import auxiliary, manual_pull
from src.ops.tasks import interactive, remote, remote_archive, output
from src.ops.debug_knowledge import shadow
assert version_patch.MigrationError is patch_ledger.MigrationError
assert version_patch.status is patch_ledger.status
assert not any(k == 'src.api' or k.startswith('src.api.') for k in sys.modules)
"""], cwd=ROOT, check=True, timeout=60)

    def test_runtime_imports_distinguish_lazy_type_and_demo_code(self):
        tree = ast.parse("""
import direct
if TYPE_CHECKING:
    import annotation
if __name__ == '__main__':
    import example
def call():
    from . import work
class Config:
    import setup
""")
        source = ROOT / 'src/proj/fixture.py'
        self.assertEqual(
            [name for node in runtime_imports(tree, top_level=True) for name in imported_modules(source, node)],
            ['direct', 'setup'],
        )
        self.assertEqual(
            [name for node in runtime_imports(tree) for name in imported_modules(source, node)],
            ['direct', 'src.proj.work', 'setup'],
        )

    def test_shared_bootstrap_is_lightweight(self):
        subprocess.run([sys.executable, '-c', """
import sys
import src.shared.cached_properties
import src.shared.duration
import src.shared.dynamic_import
import src.shared.file_ops
import src.shared.filtered
import src.shared.model_provenance
import src.shared.model_report
import src.shared.numeric
import src.shared.resource.memory
import src.shared.singleton
for namespace in ('numpy', 'torch', 'pandas', 'scipy', 'statsmodels', 'psutil',
                  'src.proj', 'src.data', 'src.res', 'src.api', 'src.ops'):
    assert namespace not in sys.modules, namespace
"""], cwd=ROOT, check=True, timeout=30)

    def test_model_operations_do_not_import_api(self):
        subprocess.run([sys.executable, '-c', """
import sys
import src.ops.model_management.ticket_service
assert 'src.api' not in sys.modules
"""], cwd=ROOT, check=True, timeout=60)

    def test_software_tests_are_outside_runtime_packages(self):
        for path in (ROOT / 'src').rglob('*.py'):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for base in node.bases:
                        self.assertNotIn(ast.unparse(base), ('unittest.TestCase', 'TestCase'), str(path))

    def test_declared_updater_dependencies_and_cycles(self):
        from src.data.update.basic import BasicCustomUpdater
        price = SimpleNamespace(DEPENDS_ON=(), UPDATE_ORDER=10)
        consumer = SimpleNamespace(DEPENDS_ON=('price',), UPDATE_ORDER=-10)
        with patch.object(BasicCustomUpdater, 'registry', {'consumer':consumer,'price':price}):
            self.assertEqual(list(BasicCustomUpdater.registered_updaters()), [price,consumer])
            price.DEPENDS_ON = ('consumer',)
            with self.assertRaisesRegex(ValueError, 'cyclic'):
                list(BasicCustomUpdater.registered_updaters())

    def test_invalid_dependencies_fail_before_any_updater_is_yielded(self):
        from src.data.update.basic import BasicCustomUpdater
        price = SimpleNamespace(DEPENDS_ON=(), UPDATE_ORDER=0)
        consumer = SimpleNamespace(DEPENDS_ON=('missing',), UPDATE_ORDER=1)
        with patch.object(BasicCustomUpdater, 'registry', {'price': price, 'consumer': consumer}):
            with self.assertRaisesRegex(ValueError, 'Missing or cyclic'):
                next(BasicCustomUpdater.registered_updaters())

    def test_newly_ready_prices_precede_lower_priority_updates(self):
        from src.data.update.basic import BasicCustomUpdater
        adj = SimpleNamespace(DEPENDS_ON=(), UPDATE_ORDER=-100)
        listing = SimpleNamespace(DEPENDS_ON=('adj',), UPDATE_ORDER=-90)
        risk = SimpleNamespace(DEPENDS_ON=(), UPDATE_ORDER=0)
        with patch.object(BasicCustomUpdater, 'registry', {'adj': adj, 'listing': listing, 'risk': risk}):
            self.assertEqual(list(BasicCustomUpdater.registered_updaters()), [adj, listing, risk])

    def test_selective_updates_follow_declared_dependencies(self):
        from src.data.update.basic import BasicCustomUpdater
        from src.api.pkgs.custom import CustomDataUpdater
        from src.proj import Base
        events = []
        price = SimpleNamespace(__name__='price', DEPENDS_ON=(), UPDATE_ORDER=10,
                                update=Mock(side_effect=lambda **kw: events.append('price') or Base.UpdateFlag.SUCCESS))
        consumer = SimpleNamespace(__name__='consumer', DEPENDS_ON=('price',), UPDATE_ORDER=-10,
                                   update=Mock(side_effect=lambda **kw: events.append('consumer') or Base.UpdateFlag.SUCCESS))
        with patch.object(BasicCustomUpdater, 'registry', {'price': price, 'consumer': consumer}):
            CustomDataUpdater.selective_update(['custom.consumer', 'custom.price'])
        self.assertEqual(events, ['price', 'consumer'])
