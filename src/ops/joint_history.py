"""Inspect the manual joint replay, verify its production handoff and pause Huatai independently."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.ops.history_control import GENERATION, handoff, history_status, phase_summary, release_id, set_hold
from src.ops.scheduling.config import runtime_dir
from src.proj import Logger, PATH
from src.shared.file_ops import file_sha256, real_tree
from src.shared.numeric.return_version import RETURN_VERSION

__all__ = ['verify_publication', 'run', 'main']

_EVIDENCE = ('review.md', 'adjprice-review.md', 'catchup.md', 'backup.md', 'cutover.md', 'readback.md', 'rollback.md')


def _record(path: Path) -> dict:
    data = json.loads(real_tree(path).read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f'Invalid record {path.name}')
    return data


def verify_publication(machine: Path) -> str:
    """Never infer production cutover from a successful candidate export or an archive decision."""
    from src.ops.financial_replay_plan import acceptance_batch

    root = machine / 'financial_version_replays' / GENERATION
    identity = release_id(machine)
    if not identity:
        raise ValueError('No active joint publication')
    receipt = _record(root / 'production.json')
    batch = acceptance_batch(receipt['batch'])
    summary = _record(batch / 'summary.json')
    plan = _record(batch / 'plan.json')
    computed = _record(root / 'computed.json')
    returns = summary.get('returns', {})
    if (not isinstance(receipt.get('operator'), str) or not receipt['operator'].strip()
            or receipt.get('handoff_sha256') != handoff(root)
            or receipt.get('summary_sha256') != file_sha256(batch / 'summary.json')
            or receipt.get('plan_sha256') != file_sha256(batch / 'plan.json')
            or plan.get('summary_sha256') != receipt['summary_sha256']
            or not summary.get('scope') or summary['scope'] != plan.get('scope')
            or summary['scope'] != real_tree(root / 'value-review-scope').read_text()
            or summary.get('status') != 'verified' or summary.get('full_cne5') is not True
            or computed.get('state') != 'complete' or not computed.get('factor_sequence')
            or not summary.get('ht_panel_dates', {}).get('total')
            or summary.get('returns') != {k: v for k, v in computed.get('returns', {}).items()
                                          if k not in ('delta', 'targets')}
            or not summary.get('snapshot') or not summary.get('commit') or not summary.get('through')
            or summary['snapshot'] != computed.get('source') or summary['commit'] != computed.get('commit')
            or summary['through'] != computed.get('through')
            or computed.get('policy') != file_sha256(real_tree(root / 'comparison.json'))
            or returns.get('adjfactor_mode') != 'reviewed' or returns.get('return_version') != RETURN_VERSION
            or returns.get('residual_policy') != 'holding_complete_v1'
            or not returns.get('plan') or returns['plan'] != computed.get('returns', {}).get('plan')
            or set(phase_summary(root).values()) != {'complete'}):
        raise ValueError('Joint release identity, scope or policy mismatch')
    sources = {'publications.jsonl': summary.get('publications_sha256'), 'coverage.jsonl': plan.get('inventory_sha256'),
               'price-sources.jsonl': summary.get('price_sources_sha256'),
               'price-comparison.jsonl': plan.get('price_comparison_sha256')}
    for name in (*_EVIDENCE, *sources):
        path = real_tree(batch / name)
        digest = sources.get(name) if name in sources else receipt['evidence'].get(name)
        if not path.stat().st_size or digest != file_sha256(path) or (name in _EVIDENCE and not path.read_bytes().strip()):
            raise ValueError(f'Missing or changed joint release evidence: {name}')
    if identity != release_id(machine):
        raise ValueError('Publication changed during verification')
    return identity


def run(guard, _slot: float) -> tuple[str, str]:
    """Continuous maintenance only verifies a separately approved, already published generation."""
    guard(stage='publication', item=GENERATION)
    return 'complete', verify_publication(PATH.lc_machine)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'pause-ht', 'release-ht'), nargs='?', default='status')
    args = parser.parse_args()
    directory = runtime_dir() / 'data-maintenance'
    root = PATH.lc_machine / 'financial_version_replays' / GENERATION
    if args.action == 'release-ht':
        verify_publication(PATH.lc_machine)
        set_hold(directory, pause=False)
    elif args.action == 'pause-ht':
        set_hold(directory, pause=True)
    Logger.stdout(history_status(directory, PATH.lc_machine))
    Logger.stdout(json.dumps(phase_summary(root), indent=2))


if __name__ == '__main__':
    main()
