"""Export an encrypted evidence snapshot using the known runtime ledger paths."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from src.automation.artifact_exchange.core import Config, sandboxed
from src.automation.baidu_backup.state_bundle import BasePoint, StateSource, capture_state, inspect_state
from src.automation.baidu_backup.state_crypto import seal_state, sealing_keys
from src.automation.console import logger
from src.automation.remote_operations.service import receipt_database
from src.automation.scheduling.backup_service import state_dir
from src.automation.version_patch import ledger_path
from src.shared.file_ops import atomic_bytes, real_tree

__all__ = ['ledger_sources', 'main']


def ledger_sources(runtime: Path, config: Config) -> tuple[StateSource, ...]:
    """Resolve source paths through their owners and exclude unscoped content."""
    return (
        StateSource('version/ledger.sqlite', ledger_path(runtime), 'sqlite', required=False),
        StateSource('maintenance/work.sqlite', runtime / 'scheduling' / 'data-maintenance' / 'work.sqlite',
                    'sqlite', required=False),
        StateSource('remote/receipts.sqlite', receipt_database(config), 'sqlite', required=False),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-sequence', required=True, type=int)
    parser.add_argument('--base-id', required=True)
    parser.add_argument('--base-sha256', required=True)
    parser.add_argument('--recovery-public', required=True, type=Path)
    parser.add_argument('--signing-private', required=True, type=Path)
    options = parser.parse_args(argv)
    if sandboxed():
        parser.error('Runtime state capture is disabled in Autofix')
    from src.proj import PATH

    try:
        config = Config.load()
        if config.role != 'publisher':
            raise ValueError('Runtime state capture requires the publisher role')
        revision = subprocess.run(['git', '-C', str(PATH.main), 'rev-parse', 'HEAD'],
                                  check=True, capture_output=True, text=True, timeout=4).stdout.strip()
        point = BasePoint(options.base_sequence, options.base_id, options.base_sha256)
        recipient, signer = sealing_keys(options.recovery_public, options.signing_private)
        staging = real_tree(state_dir() / 'sealed-runtime-state')
        staging.mkdir(mode=0o700, parents=True, exist_ok=True)
        archive = capture_state(ledger_sources(PATH.runtime, config), host=config.source_host,
                                git_revision=revision, base=point, staging=staging)
        manifest = inspect_state(archive)
        sealed = seal_state(archive, recipient, signer, binding=point.binding())
        from hashlib import sha256

        name = sha256(sealed).hexdigest() + '.state'
        output = staging / name
        atomic_bytes(output, sealed)
        logger.info('Sealed runtime evidence at %s (%s available, %s missing)',
                    output, len(manifest['files']), len(manifest['coverage']))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        logger.error('Runtime state capture failed: %s', type(exc).__name__)
        return 1


if __name__ == '__main__':
    sys.exit(main())
