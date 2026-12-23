"""Command-line entry point for the local troubleshooting knowledge workflow."""
from __future__ import annotations

import argparse
import json
import sqlite3

from src.proj.log import Logger

from .grading import STATES
from .knowledge import search_cases, search_pit, validate
from .pipeline import KnowledgeStore, batches, ingest, inventory, screen

__all__ = ['main']


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Learndl machine-local troubleshooting knowledge')
    subcommands = parser.add_subparsers(dest='command', required=True)
    subcommands.add_parser('inventory', help='Count eligible local history sources')
    subcommands.add_parser('ingest', help='Refresh changed histories and cache round screening')
    subcommands.add_parser('screen', help='Publish incident candidates and metadata-only index')
    batch_parser = subcommands.add_parser('batches', help='Write category-specific candidate batches')
    batch_parser.add_argument('--size', type=int, default=24, help='Maximum candidates in each batch')
    batch_parser.add_argument('--all', action='store_true', help='Include previously reviewed excerpts')
    search_parser = subcommands.add_parser('search', help='Search cases from the manually reviewed library')
    search_parser.add_argument('query')
    search_parser.add_argument('--limit', type=int, default=5)
    search_parser.add_argument('--category', default='')
    search_parser.add_argument('--domain', default='')
    search_parser.add_argument('--state', choices=(*STATES, 'legacy'), default='')
    search_parser.add_argument('--use', choices=('diagnosis', 'reference', 'avoid'), default='')
    search_parser.add_argument('--pit', action='store_true', help='Search the local financial evidence register')
    route = subcommands.add_parser('diagnose', help='Prepare a read-only Agent diagnosis with related cases')
    route.add_argument('query')
    route.add_argument('--limit', type=int, default=3)
    subcommands.add_parser('validate', help='Validate local cases and the candidate index')
    subcommands.add_parser('refresh', help='Refresh local case and PIT snapshots without publishing reports')
    subcommands.add_parser('report', help='Render the troubleshooting report')
    shadow = subcommands.add_parser('shadow', help='Observe locally synced evidence without scheduling work')
    shadow.add_argument('--hours', type=int, default=24)
    shadow.add_argument('--since', help='Fixed observation start with timezone, capped at --hours')
    compare = subcommands.add_parser('compare', help='Compare a frozen shadow batch with independent local labels')
    compare.add_argument('batch')
    audit = subcommands.add_parser('audit', help='Check a frozen local trial packet without executing candidate code')
    audit.add_argument('name')
    subcommands.add_parser('replay', help='Recheck frozen routing and risk decisions')
    subcommands.add_parser('evaluate', help='Evaluate case retrieval')
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one explicitly selected local workflow operation."""
    args = _parser().parse_args(argv)
    command = str(args.command)
    store = KnowledgeStore.local()
    operations = {'inventory': inventory, 'ingest': ingest, 'screen': screen, 'validate': validate}
    try:
        if command == 'compare':
            from .shadow import compare_batch

            Logger.stdout(json.dumps(compare_batch(store.root, args.batch), ensure_ascii=False, indent=2))
            return 0
        if command == 'audit':
            from .audit import audit

            result = audit(store.root, args.name)
            Logger.stdout(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result['route'] == '离线验收通过' else 1
        if command in ('shadow', 'replay'):
            from .gates import replay
            from .shadow import observe

            if command == 'shadow':
                report = observe(store, hours=args.hours, since=args.since)
            else:
                report = replay(store.root)
                from .pipeline import write_jsonl
                with store.writing():
                    write_jsonl(store.root / 'phase2' / 'replay.json', [report])
            Logger.stdout(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        if command == 'refresh':
            from .report import refresh

            Logger.stdout(json.dumps(refresh(store), ensure_ascii=False))
            return 0
        if command in ('report', 'evaluate'):
            from .report import run

            return run(command) or 0
        if command == 'diagnose':
            from .routing import diagnose

            Logger.stdout(json.dumps(diagnose(store.root / 'cases.jsonl', args.query, args.limit), ensure_ascii=False, indent=2))
            return 0
        if command == 'search':
            if args.pit and (args.state or args.use):
                raise ValueError('PIT evidence is graded separately from incident cases')
            if args.pit:
                matches = search_pit(store.root / 'pit.json', args.query, limit=args.limit)
            else:
                matches = search_cases(
                    store.root / 'cases.jsonl', args.query, limit=args.limit,
                    category=args.category, domain=args.domain, state=args.state, use=args.use,
                )
            Logger.stdout(json.dumps(matches, ensure_ascii=False, indent=2))
            return 0
        result = batches(store, size=args.size, include_reviewed=args.all) if command == 'batches' else operations[command](store)
        Logger.stdout(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result.get('errors') else 0
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        Logger.error(f'{command}: {error}')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
