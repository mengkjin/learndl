"""Inspect a managed server or accept one signed envelope on a restricted entry point."""
from __future__ import annotations

import argparse
import sqlite3
import sys

from src.automation.artifact_exchange.core import Config
from src.automation.console import logger

from .protocol import LIMIT, OPERATIONS, ProtocolError, canonical, load_json
from .service import OperationsClient, accept, mailbox_tick

__all__ = ['main']


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    modes.add_parser('accept')
    modes.add_parser('tick')
    modes.add_parser('list')
    submit = modes.add_parser('submit')
    submit.add_argument('operation', choices=OPERATIONS)
    submit.add_argument('--ticket', action='store_true')
    status = modes.add_parser('status')
    status.add_argument('request_id')
    resend = modes.add_parser('resend')
    resend.add_argument('request_id')
    resend.add_argument('--ticket', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.mode == 'list':
            sys.stdout.buffer.write(canonical(sorted(OPERATIONS)) + b'\n')
            return 0
        config = Config.load()
        if args.mode == 'accept':
            reply = accept(config, load_json(sys.stdin.buffer.read(LIMIT + 1)))
        elif args.mode == 'tick':
            mailbox_tick(config)
            return 0
        else:
            client = OperationsClient(config)
            if args.mode == 'submit':
                reply = client.submit(args.operation, prefer_ssh=not args.ticket)
            elif args.mode == 'resend':
                reply = client.deliver(args.request_id, prefer_ssh=not args.ticket)
            else:
                reply = client.status(args.request_id)
        sys.stdout.buffer.write(canonical(reply) + b'\n')
        return 0
    except ProtocolError:
        logger.error('Remote operation rejected')
        return 2
    except (OSError, ValueError, sqlite3.Error):
        logger.error('Remote operation unavailable')
        return 1


if __name__ == '__main__':
    sys.exit(main())
