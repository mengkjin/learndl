"""Compare v4 receipts to their frozen baseline and current production without publishing anything."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import portalocker

from src.ops.financial_replay_admission import VALUES_HOLD
from src.ops.financial_version_replay import _ADJUSTED_GENERATION, _publication_contents, _upper_path
from src.proj import DB, Logger, PATH
from src.shared.file_ops import atomic_bytes, file_sha256, real_tree

__all__ = ['acceptance_batch', 'main']


def acceptance_batch(name: str, *, create: bool = False) -> Path:
    """Resolve an acceptance batch outside the archive, reserving a new directory only for export."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}', name):
        raise ValueError('Invalid acceptance batch name')
    batch = real_tree(PATH.rslt_custom / 'financial_pit_review/v4_acceptance' / name)
    if create:
        batch.mkdir(parents=True, exist_ok=False)
    elif not batch.is_dir():
        raise ValueError('Missing acceptance batch')
    return batch


def _compare(root: Path, baseline: Path, batch: Path, production: dict[str, Path]) -> dict:
    summary = json.loads(real_tree(batch / 'summary.json').read_bytes())
    raw = real_tree(batch / 'publications.jsonl').read_bytes()
    if (summary['status'] != 'verified' or summary['publications_sha256'] != sha256(raw).hexdigest()
            or summary['scope'] != real_tree(root / 'value-review-scope').read_text()
            or summary['snapshot'] != real_tree(baseline / 'snapshot-id').read_text().strip()):
        raise ValueError('Invalid v4 candidate manifest')
    computed = json.loads(real_tree(root / 'computed.json').read_bytes())
    if (computed.get('state') != 'complete' or computed['commit'] != summary['commit']
            or computed['through'] != summary['through'] or computed['source'] != summary['snapshot']
            or any((root / marker).exists() for marker in (VALUES_HOLD, 'paused.json', 'stop', 'mmap-publication.json', 'failure-sample.json'))):
        raise ValueError('Replay is no longer ready for comparison')
    shadows = {Path(_upper_path(DB.DBPath.PathExact('trade', 'day', int(d))))
               for d in computed.get('returns', {}).get('delta', {})}
    shadows.update(Path(_upper_path(DB.DBPath.PathExact('trade', 'day_val', d)))
                   for d in computed.get('returns', {}).get('bse', {}).get('dates', ()))
    raw_quotes = [Path(_upper_path(DB.DBPath.Parent('trade', k))) for k in ('day', 'day_val', 'day_limit')]
    counts = Counter()
    known: set[Path] = set()
    rows = bytearray()
    for line in raw.splitlines():
        record = json.loads(line)
        path = Path(record['path'])
        layer, *parts = path.parts
        name = layer.removesuffix('-upper')
        if (any(path.is_relative_to(raw_dir) or raw_dir.is_relative_to(path) for raw_dir in raw_quotes)
                or name not in production or layer != name + '-upper' or not parts or '..' in parts
                or (name == 'data' and parts[0] in ('Interim', 'archive'))):
            raise ValueError(f'Unsafe candidate: {path}')
        candidate = record['receipt']
        if not candidate or _publication_contents(real_tree(root / path)) != candidate:
            raise ValueError(f'Candidate changed after export: {path}')
        files = {path / item for item in candidate}
        if known.intersection(files):
            raise ValueError(f'Overlapping candidates: {path}')
        known.update(files)
        old = _publication_contents(real_tree(baseline.joinpath(name, *parts)))
        live = _publication_contents(real_tree(production[name].joinpath(*parts)))
        if live == candidate:
            action = 'same'
        elif old != live:
            action = 'conflict'
        else:
            action = 'create' if live is None else 'replace'
        counts[action] += 1
        rows.extend((json.dumps(dict(path=path.as_posix(), action=action, frozen=old,
                                     production=live, candidate=candidate), sort_keys=True) + '\n').encode())
    if not known or sum(counts.values()) != summary['publications']:
        raise ValueError('Incomplete candidate inventory')
    # Side files such as HistNorm, locks or overlay whiteouts need separate classification.
    for name in production:
        folder = real_tree(root / f'{name}-upper')
        for parent, _, names in folder.walk(on_error=_fail):
            for item in names:
                relative = (parent / item).relative_to(root)
                if relative not in known:
                    action = 'input_only' if relative in shadows else 'unlisted'
                    counts[action] += 1
                    rows.extend((json.dumps(dict(path=relative.as_posix(), action=action)) + '\n').encode())
    plan = dict(scope=summary['scope'], counts=dict(counts), inventory_sha256=sha256(rows).hexdigest(),
                summary_sha256=file_sha256(batch / 'summary.json'), cutover_authorized=False)
    if 'sources' in computed.get('returns', {}):
        from src.ops.maintenance_jobs.financial_price_sources import compare_sources, source_chain

        sources = real_tree(batch / 'price-sources.jsonl').read_bytes()
        if sources != source_chain(root, baseline, computed['returns']):
            raise ValueError('Changed quote inputs after price acceptance')
        impacts, evidence = compare_sources(sources, summary['price_sources_sha256'], production['data'])
        plan['price_sources'] = impacts
        plan['price_comparison_sha256'] = sha256(evidence).hexdigest()
        atomic_bytes(batch / 'price-comparison.jsonl', evidence, replace=False)
    atomic_bytes(batch / 'coverage.jsonl', bytes(rows), replace=False)
    atomic_bytes(batch / 'plan.json', json.dumps(plan, indent=2).encode(), replace=False)
    return plan


def _fail(error: OSError) -> None:
    raise error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch')
    parser.add_argument('--adjusted', action='store_true')
    args = parser.parse_args()
    batch = acceptance_batch(args.batch)
    generation = _ADJUSTED_GENERATION if args.adjusted else 'v4'
    root = PATH.lc_machine / 'financial_version_replays' / generation
    baseline = PATH.lc_machine / 'financial_version_snapshots' / generation
    with portalocker.Lock(root.parent / 'reviewed-replay.lock', mode='rb', timeout=0,
                          flags=portalocker.LOCK_SH | portalocker.LOCK_NB):
        plan = _compare(root, baseline, batch, dict(data=PATH.data, interim=PATH.interim, results=PATH.result))
    Logger.stdout(json.dumps(plan))


if __name__ == '__main__':
    main()
