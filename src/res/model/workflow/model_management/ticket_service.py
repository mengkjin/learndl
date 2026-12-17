"""Run the model ticket queue and the restricted SSH mailbox command."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from src.automation.artifact_exchange.core import Config
from src.automation.console import logger

from .tickets import LIMIT, TicketPeer, TicketStore, service_tick

__all__ = ['main']


def _tick(config: Config):
    from src.automation.experiment_instances import ExperimentRegistry
    from src.automation.paths import MONITOR_STATE
    from src.shared.file_ops import real_tree
    from .inventory import ModelManagementContext

    state = real_tree(MONITOR_STATE / 'model_preview')
    service_tick(config, ModelManagementContext.from_monitor(config, state, ExperimentRegistry(MONITOR_STATE)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('command', choices=('tick', 'ssh'))
    args = parser.parse_args(argv)
    config = Config.load(args.config)
    if args.command == 'ssh':
        data = sys.stdin.buffer.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError('Model ticket exceeds the input limit')
        receipt = TicketStore(config).receive(TicketPeer(config), json.loads(data))
        sys.stdout.write(json.dumps(receipt) if receipt else '')
    else:
        try:
            if config.role == 'publisher':
                from src.automation.scheduling.config import runtime_dir
                from src.automation.version_patch import CodeBusy, business_lease

                try:
                    with business_lease(runtime_dir()):
                        _tick(config)
                except CodeBusy:
                    return 0
            else:
                _tick(config)
        except BlockingIOError:
            return 0
        except (OSError, ValueError, KeyError) as exc:
            logger.error(str(exc))
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
