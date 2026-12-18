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
            ('src/data/preprocess', ('src.res', 'src.ops', 'src.data.maintenance')),
            ('src/data/util/prices', ('src.data.loader', 'src.data.preprocess', 'src.data.update')),
            ('src/ops/artifact_exchange', ('src.res.rl_experimental',)),
            ('src/shared', ('src.proj', 'src.data', 'src.res', 'src.ops', 'src.api')),
            ('src/res/model/workflow/model_management', ('src.api',)),
        ]
        violations = []
        for directory, forbidden in rules:
            for path in (root / directory).rglob('*.py'):
                for node in ast.walk(ast.parse(path.read_text())):
                    if not isinstance(node, (ast.Import, ast.ImportFrom)):
                        continue
                    for name in imported_modules(path, node, root=root):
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
            with self.assertRaises(AssertionError) as error:
                self.assert_dependency_directions(root)
            self.assertEqual(str(error.exception).splitlines(), [
                '4 forbidden dependencies',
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

    def test_base_import_and_research_boundaries(self):
        rules = (
            ('src/proj', ('src.api', 'src.ops', 'src.res', 'src.data'), True),
            ('src/res', ('src.api',), False),
        )
        for directory, forbidden, top_level in rules:
            for path in (ROOT / directory).rglob('*.py'):
                for node in runtime_imports(ast.parse(path.read_bytes()), top_level=top_level):
                    for name in imported_modules(path, node):
                        self.assertFalse(
                            any(name == prefix or name.startswith(f'{prefix}.') for prefix in forbidden),
                            f'{path.relative_to(ROOT)} imports {name}',
                        )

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
import src.res.model.workflow.model_management.ticket_service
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
        from src.data.update.custom.basic import BasicCustomUpdater
        price = SimpleNamespace(DEPENDS_ON=(), UPDATE_ORDER=10)
        consumer = SimpleNamespace(DEPENDS_ON=('price',), UPDATE_ORDER=-10)
        with patch.object(BasicCustomUpdater, 'import_updaters'), patch.object(BasicCustomUpdater, 'registry', {'consumer':consumer,'price':price}):
            self.assertEqual(list(BasicCustomUpdater.iter_updaters()), [price,consumer])
            price.DEPENDS_ON = ('consumer',)
            with self.assertRaisesRegex(ValueError, 'cyclic'):
                list(BasicCustomUpdater.iter_updaters())

    def test_invalid_dependencies_fail_before_any_updater_is_yielded(self):
        from src.data.update.custom.basic import BasicCustomUpdater
        price = SimpleNamespace(DEPENDS_ON=(), UPDATE_ORDER=0)
        consumer = SimpleNamespace(DEPENDS_ON=('missing',), UPDATE_ORDER=1)
        with patch.object(BasicCustomUpdater, 'import_updaters'), patch.object(BasicCustomUpdater, 'registry', {'price': price, 'consumer': consumer}):
            with self.assertRaisesRegex(ValueError, 'Missing or cyclic'):
                next(BasicCustomUpdater.iter_updaters())

    def test_newly_ready_prices_precede_lower_priority_updates(self):
        from src.data.update.custom.basic import BasicCustomUpdater
        adj = SimpleNamespace(DEPENDS_ON=(), UPDATE_ORDER=-100)
        listing = SimpleNamespace(DEPENDS_ON=('adj',), UPDATE_ORDER=-90)
        risk = SimpleNamespace(DEPENDS_ON=(), UPDATE_ORDER=0)
        with patch.object(BasicCustomUpdater, 'import_updaters'), patch.object(BasicCustomUpdater, 'registry', {'adj': adj, 'listing': listing, 'risk': risk}):
            self.assertEqual(list(BasicCustomUpdater.iter_updaters()), [adj, listing, risk])

    def test_selective_updates_follow_declared_dependencies(self):
        from src.data.update.custom.basic import BasicCustomUpdater
        from src.data.update.updater import CustomDataUpdater
        from src.proj import Base
        events = []
        price = SimpleNamespace(__name__='price', DEPENDS_ON=(), UPDATE_ORDER=10,
                                update=Mock(side_effect=lambda **kw: events.append('price') or Base.UpdateFlag.SUCCESS))
        consumer = SimpleNamespace(__name__='consumer', DEPENDS_ON=('price',), UPDATE_ORDER=-10,
                                   update=Mock(side_effect=lambda **kw: events.append('consumer') or Base.UpdateFlag.SUCCESS))
        with patch.object(BasicCustomUpdater, 'import_updaters'), patch.object(BasicCustomUpdater, 'registry', {'price': price, 'consumer': consumer}):
            CustomDataUpdater.selective_update(['custom.consumer', 'custom.price'])
        self.assertEqual(events, ['price', 'consumer'])
