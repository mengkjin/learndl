"""Run the model ticket queue and the restricted SSH mailbox command."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from src.ops.artifact_exchange.core import Config
from src.ops.console import logger

from .inventory import management_context
from .ticket_status import TicketPeer
from .tickets import LIMIT, TicketStore, service_tick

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
        try:
            if config.role == 'publisher':
                from src.ops.scheduling.config import runtime_dir
                from src.ops.version_patch import CodeBusy, business_lease

                try:
                    with business_lease(runtime_dir()):
                        service_tick(config, management_context(config))
                except CodeBusy:
                    return 0
            else:
                service_tick(config, management_context(config))
        except BlockingIOError:
            return 0
        except (OSError, ValueError, KeyError) as exc:
            logger.error(str(exc))
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
