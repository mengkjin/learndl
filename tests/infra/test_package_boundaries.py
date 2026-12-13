"""Keep data kernels and shared services independent of their callers."""
import ast
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[2]


def imported_modules(path: Path, node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    if not node.level:
        return [node.module] if node.module else []
    package = path.relative_to(ROOT).parent.parts
    prefix = package[:len(package) - node.level + 1]
    if node.module:
        return ['.'.join((*prefix, node.module))]
    return ['.'.join((*prefix, alias.name)) for alias in node.names]


class PackageBoundaryTest(unittest.TestCase):
    def test_data_and_delivery_dependency_directions(self):
        rules = [
            ('src/data/preprocess', ('src.res', 'src.automation', 'src.data.maintenance')),
            ('src/data/util/prices', ('src.data.loader', 'src.data.preprocess', 'src.data.update')),
            ('src/automation/artifact_exchange', ('src.res.rl_experimental',)),
            ('src/shared', ('src.proj', 'src.data', 'src.res', 'src.automation', 'src.api')),
            ('src/res/model/workflow/model_management', ('src.api',)),
        ]
        for directory, forbidden in rules:
            for path in (ROOT / directory).rglob('*.py'):
                for node in ast.walk(ast.parse(path.read_text())):
                    for name in imported_modules(path, node):
                        self.assertFalse(any(name == prefix or name.startswith(f'{prefix}.') for prefix in forbidden),
                                         f'{path}: {name}')

    def test_relative_imports_resolve_within_the_repository(self):
        source = ROOT / 'src/data/preprocess/fixture.py'
        code = 'from ...automation import maintenance_stages\nfrom ... import api\nfrom . import core'
        modules = [name for node in ast.parse(code).body for name in imported_modules(source, node)]
        self.assertEqual(modules, ['src.automation', 'src.api', 'src.data.preprocess.core'])

    def test_shared_bootstrap_is_lightweight(self):
        subprocess.run([sys.executable, '-c', """
import sys
import src.shared.cached_properties
import src.shared.duration
import src.shared.dynamic_import
import src.shared.file_ops
import src.shared.filtered
import src.shared.model_provenance
import src.shared.numeric
import src.shared.resource.memory
import src.shared.singleton
for namespace in ('numpy', 'torch', 'pandas', 'scipy', 'statsmodels', 'psutil',
                  'src.proj', 'src.data', 'src.res', 'src.api', 'src.automation'):
    assert namespace not in sys.modules, namespace
"""], cwd=ROOT, check=True, timeout=30)

    def test_model_operations_do_not_import_api(self):
        subprocess.run([sys.executable, '-c', """
import sys
import src.res.model.workflow.model_management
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
