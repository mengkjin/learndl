"""Exercise checkout-local registration and the first writer in a blank checkout."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.automation.machine_registration import register_machine
from src.shared.machine_config import resolve_machine_profile
from src.shared.project_root import checkout_python

ROOT = Path(__file__).resolve().parents[2]
IDENTITY = ('test-host-id', 'test-host')


class MachineRegistrationTest(unittest.TestCase):
    def test_unknown_machine_and_legacy_registry_are_read_only(self):
        with TemporaryDirectory() as directory, patch(
            'src.shared.machine_config.machine_identity', return_value=IDENTITY,
        ):
            root = Path(directory)
            secret = root / '.secret'
            with self.assertRaisesRegex(RuntimeError, 'src.automation.machine_registration'):
                resolve_machine_profile(secret)
            self.assertFalse(secret.exists())
            secret.mkdir()
            registry = secret / 'machines.json'
            profile = {'name': 'test-host', 'cuda_server': True,
                       'main_path': str(root), 'python_path': sys.executable}
            original = json.dumps({'test-host': profile})
            registry.write_text(original)
            self.assertTrue(resolve_machine_profile(secret).cuda_server)
            self.assertEqual(registry.read_text(), original)
            self.assertEqual(list(secret.iterdir()), [registry])

    def test_explicit_binding_preserves_existing_configured_profile(self):
        with TemporaryDirectory() as directory, patch(
            'src.shared.machine_config.machine_identity', return_value=IDENTITY,
        ), patch('src.automation.machine_registration.machine_identity', return_value=IDENTITY):
            root = Path(directory)
            production = root / 'production data'
            created = register_machine(root, name='research-node', production_root=production, updatable=True)
            registry = root / '.secret' / 'machines.yaml'
            original = registry.read_bytes()
            self.assertEqual(register_machine(root, name='research-node'), created)
            self.assertEqual(resolve_machine_profile(root / '.secret'), created)
            with self.assertRaisesRegex(ValueError, 'already exists'):
                register_machine(root, name='research-node', production_root=root)
            self.assertEqual(registry.read_bytes(), original)
            self.assertFalse(production.exists())

    def test_registration_supplies_the_interpreter_when_checkout_has_no_environment(self):
        with TemporaryDirectory() as directory, patch(
            'src.shared.machine_config.machine_identity', return_value=IDENTITY,
        ), patch('src.automation.machine_registration.machine_identity', return_value=IDENTITY):
            root = Path(directory)
            python = Path(sys.executable)
            register_machine(root, name='research-node', python=python)
            clean_bootstrap = """
from pathlib import Path
import os
import sys
from src.shared.project_root import checkout_python
os.environ.pop('LEARNDL_PYTHON', None)
root = Path(sys.argv[1])
sys.executable = str(root / 'system bootstrap')
assert checkout_python(root) == sys.argv[2]
"""
            result = subprocess.run([sys.executable, '-S', '-c', clean_bootstrap, str(root), str(python)],
                                    cwd=ROOT, capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            with patch.dict('os.environ', {'LEARNDL_PYTHON': ''}), patch(
                'src.shared.project_root.sys.executable', str(root / 'unused bootstrap Python'),
            ):
                self.assertEqual(checkout_python(root), str(python))

    def test_blank_checkout_import_and_first_write(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            production = base / 'production data'
            checkout = base / 'blank checkout'
            shutil.copytree(ROOT / 'src', checkout / 'src', ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copy2(ROOT / 'pyproject.toml', checkout)
            shutil.copytree(ROOT / 'configs', checkout / 'configs')
            shutil.copytree(ROOT / '.resources' / 'default_data', checkout / '.resources' / 'default_data')
            command = [sys.executable, '-m', 'src.automation.launcher', 'register-machine',
                       '--name', 'test-blank', '--production-root', str(production)]
            register = subprocess.run(command, cwd=checkout, capture_output=True, text=True, timeout=30)
            self.assertEqual(register.returncode, 0, register.stderr + register.stdout)
            code = """
from pathlib import Path
import sys
from src.proj import MACHINE, PATH, Load, Save
from src.proj.log.logger import LOG_FILE

assert PATH.main == Path.cwd()
assert MACHINE.name == 'test-blank'
assert PATH.production == Path(sys.argv[1])
assert not PATH.production.exists()
for directory in (PATH.logs, PATH.local, PATH.model, PATH.result):
    assert not directory.exists(), directory

assert LOG_FILE.read() == []
assert not PATH.logs.exists()
target = PATH.checkpoint / 'first write' / 'value.pt'
Save.torch({'value': 123}, target)
assert Load.torch(target) == {'value': 123}
for directory in (PATH.logs, PATH.local, PATH.model, PATH.result, PATH.db, PATH.datablock):
    assert not directory.exists(), directory
LOG_FILE.write('written after import')
assert LOG_FILE.log_file.is_file()
assert not PATH.local.exists()

from src.api.calls.files import ModelArchiveOperations

assert ModelArchiveOperations._iter_current_models(print_paths=False) == []
assert not PATH.model.exists()

import pandas as pd
from src.proj.db.interface.db_path import DBPath

calendar = pd.DataFrame({'calendar': [20240102, 20240103], 'trade': [1, 1]})
Save.df(calendar, DBPath.PathExact('information', 'calendar'))
from src.res.factor.core.agency.portfolio_accountant import PortfolioAccountManager

account_dir = PATH.fmp_acc / 'first portfolio'
manager = PortfolioAccountManager(account_dir).load_dir()
assert not manager.accounts
assert not PATH.fmp_acc.exists()

import tarfile
from src.data.update.hfm.updater import JSDataUpdater
from unittest.mock import patch

share = PATH.production / 'incoming updates'
share.mkdir()
incoming = share / 'DB_updater.shared.tar'
incoming.touch()
with patch.object(JSDataUpdater, 'UPDATER_SEARCH_DIRS', [PATH.updater, share]):
    assert JSDataUpdater.get_updater_paths() == [incoming]
    assert not PATH.updater.exists()
    updater = JSDataUpdater()
    output = DBPath.PathExact('models', 'risk_exp', 20240102)
    updater.handle_result(pd.DataFrame({'secid': [1]}), output)
    with tarfile.open(updater.Updater) as archive:
        assert archive.getnames() == [output.relative_to(PATH.data).as_posix()]
    assert updater.Updater in JSDataUpdater.get_updater_paths()

from src.data.containers.datacache import DataCache
from src.res.factor.calculator.hierarchy import StockFactorHierarchy

cache = PATH.datacache
DataCache.purge_all(confirm=True)
assert not cache.exists()
with patch.object(type(cache), 'iterdir', side_effect=PermissionError('unreadable cache')):
    try:
        DataCache.purge_all(confirm=True)
    except PermissionError:
        pass
    else:
        raise AssertionError('Cache purge hid a filesystem error')

share = PATH.production / 'shared catalog'
with patch.object(MACHINE, 'updatable', True), patch.object(PATH, 'share_folder', share):
    with patch.object(StockFactorHierarchy, 'full_factor_table',
                      return_value=pd.DataFrame({'factor_name': ['sample']})):
        StockFactorHierarchy.export_factor_table()
    for file in StockFactorHierarchy.factor_table_paths():
        assert pd.read_csv(file).factor_name.tolist() == ['sample']
"""
            result = subprocess.run([sys.executable, '-c', code, str(production)], cwd=checkout,
                                    capture_output=True, text=True, timeout=45)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
