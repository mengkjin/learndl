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
        from src.api.learndl_monitor.artifact_library import Library

        try:
            if config.role == 'publisher':
                from src.automation.scheduling.config import runtime_dir
                from src.automation.version_patch import CodeBusy, business_lease

                try:
                    with business_lease(runtime_dir()):
                        service_tick(config, Library('model_preview', config=config).management_context())
                except CodeBusy:
                    return 0
            else:
                service_tick(config, Library('model_preview', config=config).management_context())
        except BlockingIOError:
            return 0
        except (OSError, ValueError, KeyError) as exc:
            logger.error(str(exc))
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
