"""Pin Custom registration, imports, logging and legacy module identity."""
from __future__ import annotations

import ast
from importlib import import_module
from pathlib import Path
import subprocess
import sys
from unittest import TestCase
from unittest.mock import patch

from tests.infra.test_package_boundaries import ROOT, imported_modules, runtime_imports

__all__ = ['ResearchBoundaryTest']

_ORDER = (
    'STUpdater', 'CNE5Updater', 'AdjPriceUpdater', 'ListingPriceUpdater', 'Alpha158Updater',
    'CustomIndexUpdater', 'DailyRiskUpdater', 'ClassicLabelsUpdater', 'MarketDailyRiskUpdater',
    'MultiKlineUpdater', 'WeekRankLoserUpdater', 'MinCharsDailyUpdater', 'MinCharsRollUpdater',
    'MinCharsTaggedUpdater',
)


class ResearchBoundaryTest(TestCase):
    def isolated(self, script: str):
        subprocess.run([sys.executable, '-B', '-c', script], cwd=ROOT, timeout=60, check=True)

    def test_factor_import_does_not_populate_a_job_registry(self):
        self.isolated("""
import sys
from src.res.factor.api import RiskModelUpdater
from src.res.risk import RiskModelUpdater as direct
assert RiskModelUpdater is direct
for package in ('src.data.download', 'src.data.update', 'src.res.derived', 'src.res.risk.cne5'):
    assert package not in sys.modules, package
""")

    def test_menu_and_plan_in_either_import_order(self):
        for prelude in ('', 'import src.res.derived.week_rank_loser, src.data.transform.multi_kline'):
            self.isolated(f"""
import sys
{prelude}
from src.api.pkgs.custom import CustomDataUpdater
from src.data import CustomDataUpdater as legacy
from src.data.update.custom.basic import BasicCustomUpdater
assert CustomDataUpdater is legacy
keys = legacy.selection_tree().all_leaf_keys()
assert len(keys) == len(set(keys)), keys
assert 'custom.CustomIndexUpdater.MicroCap_400' in keys
assert keys.count('risk.cne5') == 1
assert 'src.data.download' not in sys.modules
from src.api.pkgs.data_schedule import update_plan
plan = [name for batch in update_plan() for name in batch.names]
assert plan.pop(1) == 'SellsideDataUpdater'
assert tuple(n for n in plan if n in {_ORDER!r}) == {_ORDER!r}, plan
assert tuple(job.__name__ for job in BasicCustomUpdater.iter_updaters()) == tuple(plan)
for package in ('src.res.factor', 'src.res.model', 'src.res.risk.cne5'):
    assert package not in sys.modules, package
""")

    def test_aliases_share_state_and_classes(self):
        from src.api.pkgs.custom import CustomDataUpdater
        from src.data.update.basic import BasicCustomUpdater
        from src.data.update.custom import BasicCustomUpdater as old
        self.assertIs(old, BasicCustomUpdater)
        for updater in CustomDataUpdater.iter_updaters():
            if updater.__name__ not in _ORDER:
                continue
            module = updater.__module__
            suffix = module.removeprefix('src.data.transform.').removeprefix('src.res.derived.')
            legacy = import_module('src.data.update.custom.' + suffix)
            self.assertIs(legacy, import_module(module))
            self.assertIs(getattr(legacy, updater.__name__), updater)
        for before, after in (
            ('factor.core.classes.risk_model', 'risk.risk_model'),
            ('factor.core.classes.general_model', 'general_model'),
            ('factor.risk.cne5', 'risk.cne5'),
        ):
            self.assertIs(import_module('src.res.' + before), import_module('src.res.' + after))

    def test_register_once_and_log_exact_forced_window(self):
        from src.api.pkgs.custom import CustomDataUpdater, discover_updaters
        from src.data.update.basic import BasicCustomUpdater
        from src.proj import Base, CALENDAR
        discover_updaters()
        calls = []
        with patch.dict(BasicCustomUpdater.registry):
            class SampleUpdater(BasicCustomUpdater):
                DEPENDS_ON = ('STUpdater',)

                @classmethod
                def proceed_update(cls, start=None, end=None, overwrite=False, **kwargs):
                    calls.append((start, end, overwrite, cls.logger.name, cls.logger.indent, cls.logger.vb_level))
                    return Base.UpdateFlag.SUCCESS

            key = 'custom.SampleUpdater'
            self.assertEqual(CustomDataUpdater.selection_tree().all_leaf_keys().count(key), 1)
            with (patch.object(SampleUpdater.logger, 'success') as success,
                  patch.object(SampleUpdater.logger, 'note') as note,
                  patch.object(CALENDAR, 'update_schedule', return_value=(20240103, 20240104))):
                for force in (False, True):
                    status = CustomDataUpdater.selective_update(
                        [key, key], force=force, start=20240103 if force else None,
                        end=20240104 if force else None, indent=2, vb_level=1,
                    )
                    self.assertEqual(status, Base.UpdateFlag.SUCCESS)
                self.assertEqual(success.call_count, 2)
                self.assertEqual(note.call_count, 2)
                self.assertIn('SampleUpdater', success.call_args.args[0])
            self.assertEqual(calls, [
                (20240103, 20240104, force, 'SampleUpdater', 2, 1) for force in (False, True)
            ])
        self.assertNotIn('SampleUpdater', BasicCustomUpdater.registry)

    def test_discovery_recurses_and_preserves_old_extensions(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from src.api.pkgs import custom

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = (
                'src/data/transform/a.py', 'src/res/derived/nested/b.py',
                'src/data/update/custom/local.py', 'src/data/update/custom/a.py',
                'src/res/derived/_helpers.py',
            )
            for name in files:
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.touch()
            with (patch.object(custom, 'PATH', SimpleNamespace(main=root)),
                  patch.object(custom, 'import_module') as load):
                custom.discover_updaters.__wrapped__()
            self.assertEqual([call.args[0] for call in load.call_args_list], [
                'src.data.transform.a', 'src.res.derived.nested.b', 'src.data.update.custom.local',
            ])

    def test_dependency_directions(self):
        for directory, forbidden in (
            ('data', ('src.res',)),
            ('res/factor', ('src.data.update', 'src.data.download', 'src.res.derived')),
            ('res/model', ('src.res.derived', 'src.data.update.custom')),
            ('res/derived', ('src.res.factor', 'src.res.model', 'src.data.download')),
            *((f'res/{domain}', ('src.res.factor', 'src.res.model', 'src.res.derived',
                                  'src.data.update', 'src.data.download'))
              for domain in ('portfolio', 'risk', 'universe')),
        ):
            for path in (ROOT / 'src' / directory).rglob('*.py'):
                # Only these historical aliases may refer to their replacement in res.
                if path.parent == ROOT / 'src/data/update/custom' and path.stem in {
                    'alpha158', 'cne5', 'custom_index', 'daily_risk', 'labels',
                    'market_daily_risk', 'week_rank_loser',
                }:
                    continue
                self.check_module(path, forbidden)

    def check_module(self, path: Path, forbidden: tuple[str, ...]):
        for node in runtime_imports(ast.parse(path.read_bytes())):
            for name in imported_modules(path, node):
                self.assertFalse(any(name == p or name.startswith(p + '.') for p in forbidden),
                                 f'{path.relative_to(ROOT)} imports {name}')
