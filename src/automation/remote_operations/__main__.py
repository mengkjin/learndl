"""Inspect a managed server or accept one signed envelope on a restricted entry point."""
from __future__ import annotations

import argparse
import sqlite3
from subprocess import run
import sys

from src.automation.artifact_exchange.core import Config
from src.automation.console import logger

from .managed import interactive_upgrade_command, managed_operations, model_tickets
from .protocol import LIMIT, OPERATIONS, ProtocolError, canonical, identifier, load_json
from .service import OperationsClient, accept, mailbox_tick

__all__ = ['main']


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    modes.add_parser('accept')
    modes.add_parser('tick')
    modes.add_parser('list')
    modes.add_parser('catalog')
    tickets = modes.add_parser('model-tickets')
    tickets.add_argument('--id')
    modes.add_parser('project-upgrade')
    confirm = modes.add_parser('stop-confirm')
    confirm.add_argument('preview_id')
    submit = modes.add_parser('submit')
    submit.add_argument('operation', choices=OPERATIONS)
    submit.add_argument('--ticket', action='store_true')
    submit.add_argument('--remote-only', action='store_true')
    submit.add_argument('--parameters', type=lambda value: load_json(value.encode()), default={})
    status = modes.add_parser('status')
    status.add_argument('request_id')
    resend = modes.add_parser('resend')
    resend.add_argument('request_id')
    channel = resend.add_mutually_exclusive_group()
    channel.add_argument('--ticket', action='store_true')
    channel.add_argument('--ssh', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.mode == 'list':
            sys.stdout.buffer.write(canonical(sorted(row['operation'] for row in managed_operations())) + b'\n')
            return 0
        if args.mode == 'catalog':
            sys.stdout.buffer.write(canonical(managed_operations()) + b'\n')
            return 0
        if args.mode == 'model-tickets':
            if args.id is not None:
                identifier(args.id)
            rows = model_tickets().list()
            result = rows if args.id is None else next((row for row in rows if row['id'] == args.id), None)
            sys.stdout.buffer.write(canonical(result) + b'\n')
            return 0
        if args.mode == 'project-upgrade':
            if not sys.stdin.isatty() or not sys.stdout.isatty():
                raise ProtocolError('Project upgrade requires an interactive terminal')
            outcome = run(interactive_upgrade_command(), check=False)
            return outcome.returncode if outcome.returncode >= 0 else 128 - outcome.returncode
        config = Config.load()
        if args.mode == 'accept':
            from src.automation.version_patch import CodeBusy

            try:
                reply = accept(config, load_json(sys.stdin.buffer.read(LIMIT + 1)), guard_checkout=True)
            except CodeBusy:
                logger.error('Checkout is busy. Retry the same remote request.')
                return 1
        elif args.mode == 'stop-confirm':
            from .stop import confirm_interactive

            reply = confirm_interactive(config, args.preview_id)
        elif args.mode == 'tick':
            mailbox_tick(config)
            return 0
        else:
            client = OperationsClient(config)
            if args.mode == 'submit':
                if (args.operation == 'analysis.ic' and not args.remote_only
                        and (local := client.local_analysis(args.parameters))):
                    reply = {'status': 'local', 'local_report': local}
                else:
                    reply = client.submit(args.operation, parameters=args.parameters, prefer_ssh=not args.ticket)
            elif args.mode == 'resend':
                reply = client.deliver(args.request_id, prefer_ssh=False if args.ticket else True if args.ssh else None,
                                       require_channel=args.ticket or args.ssh)
            else:
                receipt = client.status(args.request_id)
                reply = ({'receipt': receipt, 'local_report': client.report_from_receipt(receipt)}
                         if receipt and receipt['result'].get('code') == 'report_status' else receipt)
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
