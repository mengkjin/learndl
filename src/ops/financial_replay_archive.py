"""Inspect or reversibly relocate the reviewed v4 legacy files after production acceptance."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import portalocker

from src.ops.financial_replay_admission import VALUES_HOLD
from src.ops.financial_replay_plan import acceptance_batch
from src.ops.scheduling import backup_service, maintenance_gate
from src.ops.scheduling.autofix_store import state_dir
from src.proj import Logger, PATH
from src.shared.file_ops import atomic_bytes, file_sha256, file_stat_fingerprint, move_no_replace, real_tree

__all__ = ['main']

_MANIFEST = PATH.resource / 'default_data/maintenance/v4_legacy_archive.tsv'
_DIGEST = 'bc257f053c6af5087c5f5edf04136dac78c9c1e17c8f7bf864489dac7ebac0cb'
_ARCHIVE = Path('archive/v4-legacy')
_CHECKS = ('review', 'catchup', 'backup', 'cutover', 'readback', 'rollback', 'retirement')


@dataclass(frozen=True)
class _File:
    path: Path
    size: int
    digest: str


def _files() -> list[_File]:
    raw = _MANIFEST.read_bytes()
    if sha256(raw).hexdigest() != _DIGEST:
        raise ValueError('Legacy inventory differs from the reviewed list')
    entries = []
    for line in raw.decode().splitlines():
        name, size, digest = line.split('\t')
        entries.append(_File(Path(name), int(size), digest))
    return entries


def _locations(data: Path, entry: _File) -> tuple[Path, Path]:
    return real_tree(data / entry.path), real_tree(data / _ARCHIVE / entry.path)


def _inspect(data: Path, entries: list[_File], *, retiring: bool = False) -> dict[Path, tuple[bool, list[str | int | None]]]:
    """Check the entire batch first. A split batch can resume in either direction."""
    states = {}
    device = data.stat().st_dev
    for entry in entries:
        live, stored = _locations(data, entry)
        archived = stored.exists()
        if live.exists() == archived:
            raise ValueError(f'Expected exactly one live or archived file: {entry.path}')
        if retiring and entry.path.parts[0] == 'DataBase':
            official = real_tree(live.parent.parent / live.name)
            if not official.is_file() or not official.stat().st_size:
                raise ValueError(f'Missing official partition: {official}')
        current = stored if archived else live
        before = file_stat_fingerprint(current)
        state = current.stat()
        if (not current.is_file() or state.st_nlink != 1 or state.st_dev != device
                or state.st_size != entry.size or file_sha256(current) != entry.digest
                or before != file_stat_fingerprint(current)):
            raise ValueError(f'Legacy file changed or unsafe: {current}')
        target = live if archived else stored
        if next(p for p in target.parents if p.exists()).stat().st_dev != device:
            raise ValueError(f'Refusing a cross-device move: {target}')
        states[entry.path] = (archived, before)
    return states


def _relocate(data: Path, entries: list[_File], *, archive: bool) -> int:
    states = _inspect(data, entries, retiring=archive)
    moved = 0
    for entry in entries:
        archived, before = states[entry.path]
        if archived == archive:
            continue
        live, stored = _locations(data, entry)
        source, target = (live, stored) if archive else (stored, live)
        target.parent.mkdir(parents=True, exist_ok=True)
        if file_stat_fingerprint(source) != before:
            raise ValueError(f'File changed during relocation: {source}')
        move_no_replace(source, target)
        moved += 1
    checked = _inspect(data, entries, retiring=archive)
    if any(done != archive for done, _ in checked.values()):
        raise ValueError('Legacy archive readback failed')
    return moved


def _check_backup() -> None:
    for path, expected in backup_service.backup_targets().items():
        if real_tree(path).read_bytes() != bytes.fromhex(expected):
            raise ValueError(f'Install and verify the current backup worker before archiving: {path}')


def _draft(batch: Path) -> None:
    """Bind evidence to a reviewable draft. Approval always requires an explicit decision."""
    summary = json.loads(real_tree(batch / 'summary.json').read_bytes())
    evidence = {}
    for name in _CHECKS:
        path = real_tree(batch / f'{name}.md')
        if not path.read_bytes().strip():
            raise ValueError(f'Empty closeout evidence: {path}')
        evidence[name] = file_sha256(path)
    record = dict(scope=summary['scope'], summary_sha256=file_sha256(batch / 'summary.json'),
                  plan_sha256=file_sha256(real_tree(batch / 'plan.json')), archive_approved=False, evidence=evidence)
    atomic_bytes(batch / 'closeout.draft.json', json.dumps(record, indent=2).encode(), replace=False)


def _check_closeout(batch: Path, replay: Path) -> None:
    if any((replay / name).exists() for name in (VALUES_HOLD, 'paused.json', 'stop', 'failure-sample.json', 'mmap-publication.json')):
        raise ValueError('Replay still blocked')
    computed = json.loads(real_tree(replay / 'computed.json').read_bytes())
    summary = json.loads(real_tree(batch / 'summary.json').read_bytes())
    plan = json.loads(real_tree(batch / 'plan.json').read_bytes())
    record = json.loads(real_tree(batch / 'closeout.json').read_bytes())
    if (computed.get('state') != 'complete' or summary.get('status') != 'verified'
            or not summary.get('scope') or summary['scope'] != real_tree(replay / 'value-review-scope').read_text()
            or summary['commit'] != computed['commit'] or summary['through'] != computed['through']
            or summary['snapshot'] != computed['source']
            or summary['publications_sha256'] != file_sha256(real_tree(batch / 'publications.jsonl'))
            or plan['scope'] != summary['scope'] or plan['summary_sha256'] != record['summary_sha256']
            or plan['inventory_sha256'] != file_sha256(real_tree(batch / 'coverage.jsonl'))
            or record['plan_sha256'] != file_sha256(batch / 'plan.json')
            or record['scope'] != summary['scope'] or record['summary_sha256'] != file_sha256(batch / 'summary.json')
            or record.get('archive_approved') is not True):
        raise ValueError('Missing or inconsistent v4 closeout evidence')
    for name in _CHECKS:
        path = real_tree(batch / f'{name}.md')
        if not path.read_bytes().strip() or record['evidence'][name] != file_sha256(path):
            raise ValueError(f'Invalid closeout evidence: {path}')


def main(argv: list[str] | None = None) -> None:
    """Default to read-only checks. Explicit relocation requires a quiet maintenance window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=('inspect', 'draft', 'archive', 'restore'), default='inspect')
    parser.add_argument('--batch')
    args = parser.parse_args(argv)
    entries = _files()
    data = real_tree(PATH.data)
    if args.action == 'inspect':
        states = _inspect(data, entries, retiring=True)
        Logger.stdout(f'Legacy files verified: {len(states)}, bytes: {sum(e.size for e in entries)}, '
                      f'archived: {sum(done for done, _ in states.values())}')
        return
    if not args.batch:
        parser.error('Choose an existing acceptance batch with --batch')
    batch = acceptance_batch(args.batch)
    if args.action == 'draft':
        _draft(batch)
        return
    control = state_dir()
    maintenance_gate.require_outer_admission(control)
    archive = args.action == 'archive'
    with (maintenance_gate.permit(exclusive=True, blocking=False, directory=control),
          portalocker.Lock(str(backup_service.state_dir() / 'worker.lock'), mode='a', timeout=0)):
        if archive:
            _check_backup()
            _check_closeout(batch, PATH.lc_machine / 'financial_version_replays/v4')
        index = real_tree(batch / 'legacy.tsv')
        if not index.exists() and archive:
            atomic_bytes(index, _MANIFEST.read_bytes(), replace=False)
        if file_sha256(index) != _DIGEST:
            raise ValueError('Unrecognized legacy archive batch')
        moved = _relocate(data, entries, archive=archive)
        now = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        receipt = dict(action=args.action, manifest=_DIGEST, verified=len(entries), moved=moved,
                       root=str(data / _ARCHIVE), utc=now)
        atomic_bytes(batch / f'{args.action}-{now}.json', json.dumps(receipt).encode(), replace=False)
        Logger.stdout(f'Legacy {args.action} complete: {moved} moved, {len(entries)} verified')


if __name__ == '__main__':
    main()
