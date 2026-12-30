"""Classify pinned master transitions and verify cumulative experimental revisions."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.ops.patch_ledger import PATCH_DIRECTORY, VERSION_FILE, code_version, parse_code_version, version_key
from src.shared.experimental_version import MANIFEST, display_version, history, local_revision

__all__ = ['Git', 'Transition', 'classify', 'verify_checkout', 'manifest_at']

Git = Callable[[list[str]], str]


@dataclass(frozen=True)
class Transition:
    kind: str
    full_version: str | None = None


def manifest_at(git: Git, ref: str) -> str | None:
    if git(['ls-tree', '--name-only', ref, '--', MANIFEST]) != MANIFEST:
        return None
    return git(['show', f'{ref}:{MANIFEST}'])


def _verify_undo(git: Git, entry: dict, previous: list[dict]) -> None:
    original = next(row for row in previous if row['id'] == entry['reverts'])
    if original['changes'].keys() != entry['changes'].keys():
        raise ValueError('Undo must cover exactly the original experiment paths')
    for path, blob in original['changes'].items():
        for ref, expected in ((entry['parent'], blob), (original['parent'], entry['changes'][path])):
            item = git(['ls-tree', '-z', ref, '--', f':(literal){path}'])
            actual = item.split('\t', 1)[0].split()[-1] if item else '0' * len(expected)
            if actual != expected:
                raise ValueError('Undo conflicts with subsequent edits or does not restore original content')


def _verify_changes(git: Git, commit: str, entry: dict) -> None:
    if git(['show', '-s', '--format=%P', commit]) != entry['parent']:
        raise ValueError('Experiment parent mismatch or merge commit')
    raw = git(['diff', '--raw', '--no-abbrev', '--no-renames', '-z', entry['parent'], commit])
    items = raw.rstrip('\0').split('\0')
    changes = {}
    for header, path in zip(items[::2], items[1::2], strict=True):
        old, new, _, blob, status = header.split()
        if (status not in {'A', 'M', 'D'} or old[1:] not in {'100644', '000000'}
                or new not in {'100644', '000000'}):
            raise ValueError('Unsupported experiment file mode or change')
        if (path.startswith((PATCH_DIRECTORY + '/', 'scripts/.version_autofix/', 'configs/automation/'))
                or path in {VERSION_FILE, 'src/ops/version_patch.py', 'src/ops/patch_ledger.py', 'src/ops/patch_admission.py'}):
            raise ValueError('Experiment cannot change release, migration or automation contracts')
        if path != MANIFEST:
            changes[path] = blob
    if changes != entry['changes']:
        raise ValueError('Experiment changes differ from the recorded paths or blobs')


def classify(git: Git, before: str, target: str) -> Transition:
    """Trust the existing checkout history, then verify every new manifest transition."""
    paths = git(['diff', '--name-only', before, target, '--', VERSION_FILE, MANIFEST]).splitlines()
    commits = git(['log', '--first-parent', '--reverse', '--format=%H', f'{before}..{target}', '--', MANIFEST])
    if not paths and not commits:
        source = manifest_at(git, target)
        if source is None:
            return Transition('ordinary')
        base = parse_code_version(git(['show', f'{target}:{VERSION_FILE}']))
        return Transition('ordinary', display_version(base, len(history(base, source))))
    old, new = (parse_code_version(git(['show', f'{ref}:{VERSION_FILE}'])) for ref in (before, target))
    formal = version_key(new) > version_key(old)
    if version_key(new) < version_key(old):
        raise ValueError('Formal version regression')
    entries = history(old, manifest_at(git, before))
    base = old
    for commit in commits.splitlines():
        current = parse_code_version(git(['show', f'{commit}:{VERSION_FILE}']))
        following = history(current, manifest_at(git, commit))
        if current != base:
            if version_key(current) <= version_key(base):
                raise ValueError('Experiment base regression')
            entries = []
            base = current
            if not following:
                continue
        if len(following) != len(entries) + 1 or following[:-1] != entries:
            raise ValueError('Experiment history was rewritten, reset or skipped')
        if 'reverts' in following[-1]:
            _verify_undo(git, following[-1], entries)
        _verify_changes(git, commit, following[-1])
        entries = following
    if entries != history(new, manifest_at(git, target)):
        raise ValueError('Experiment history does not match target')
    if not formal and commits:
        if git(['rev-list', '--reverse', f'{before}..{target}']) != commits:
            raise ValueError('Unverified commits mixed with experimental revisions')
        return Transition('experimental', display_version(new, len(entries)))
    return Transition('formal' if formal else 'ordinary', display_version(new, len(entries)))


def verify_checkout(root: Path, expected: str) -> None:
    base = code_version(root)
    if display_version(base, local_revision(root, base)) != expected:
        raise ValueError('Checked out version differs from verified target')
