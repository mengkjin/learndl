"""Check the publisher, receiver and log handoff dependency boundaries in fresh workers."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from unittest import TestCase

__all__ = ['ExchangeIsolationTest']


class ExchangeIsolationTest(TestCase):
    def test_configuration_and_handoff_do_not_import_package_processing(self):
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.ops.artifact_exchange import Config
from src.ops.tasks.log_handoff import settings
from src.shared.artifact_config import Config as SharedConfig

assert Config is SharedConfig
with TemporaryDirectory() as tmp, patch.object(Config, 'load', return_value=Config()):
    _, enabled = settings(Path(tmp))
    assert not enabled
assert 'src.ops.artifact_exchange.core' not in sys.modules
assert 'src.ops.artifact_exchange.receiver' not in sys.modules
"""], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)

    def test_old_publisher_lazy_imports_and_cached_configuration(self):
        subprocess.run([sys.executable, '-B', '-c', """
import os
import sys
from unittest.mock import patch
from src.shared import artifact_config

# A running publisher has the pre-split Config cached before a manual checkout.
vars(artifact_config).pop('sandboxed', None)
from src.ops.artifact_exchange import manifest, research
from src.ops.artifact_exchange.model_builds import validate_model_members
from src.ops.artifact_exchange.production import PAYLOAD, finished_report, members
assert validate_model_members is manifest.validate_model_members
assert members is manifest.production_members
assert PAYLOAD == manifest.PAYLOAD and finished_report is manifest.finished_report
with patch.dict(os.environ, LEARNDL_AUTOFIX_ID='test'):
    assert research.sandboxed()
    assert research.publish_artifacts('test', 'one', []) == [{'status': 'skipped', 'reason': 'autofix'}]
assert 'src.ops.artifact_exchange.receiver' not in sys.modules
"""], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)

    def test_cli_publish_and_retry_do_not_import_receiver(self):
        subprocess.run([sys.executable, '-B', '-c', """
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.ops.artifact_exchange.__main__ import main
from src.shared.artifact_config import Config

with TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    (root / 'share/.stfolder').mkdir(parents=True)
    config = Config(True, 'publisher', root / 'share', root / 'state', root / 'results', source_host='source')
    path = root / 'report.csv'
    path.write_bytes(b'column\\n1\\n')
    with patch.object(Config, 'load', return_value=config):
        assert main(['publish', str(path), '--task', 'test', '--run-id', 'one', '--experiment', 'test']) == 0
        assert main(['retry']) == 0
    assert len(list(config.inbox.rglob('*.transfer.zip'))) == 1
    assert 'src.ops.artifact_exchange.receiver' not in sys.modules
    assert 'src.ops.artifact_exchange.management' not in sys.modules
"""], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)

    def test_publish_and_retry_leave_receiver_and_business_handlers_unloaded(self):
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from src.ops.artifact_exchange import ArtifactSpec, Config, publish_artifacts
from src.ops.artifact_exchange.core import retry

with TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    (root / 'share/.stfolder').mkdir(parents=True)
    sender = Config(True, 'publisher', root / 'share', root / 'state', root / 'results', source_host='source')
    path = root / 'report.csv'
    path.write_bytes(b'column\\n1\\n')
    [packet] = publish_artifacts('test', 'one', [ArtifactSpec(path)], config=sender)
    assert packet['status'] == 'published'
    assert retry(sender) == []
    assert not {
        'src.ops.artifact_exchange.receiver', 'src.ops.artifact_exchange.production',
        'src.ops.artifact_exchange.model_builds', 'src.ops.artifact_exchange.model_metadata',
        'src.ops.artifact_exchange.trading_ports_mail', 'src.ops.tasks.remote_archive',
    }.intersection(sys.modules)
    from src.ops.artifact_exchange import receive
    from src.ops.artifact_exchange.receiver import receive as receive_packages
    assert receive is receive_packages
    receiver = Config(True, 'receiver', root / 'share', root / 'local', root / 'received')
    [receipt] = receive(receiver)
    assert receipt['id'] == packet['id'] and receipt['status'] == 'received'
    assert (Path(receipt['target']) / 'results/report.csv').read_bytes() == path.read_bytes()
    assert receive(receiver) == []
"""], cwd=Path(__file__).resolve().parents[2], check=True, timeout=30)
