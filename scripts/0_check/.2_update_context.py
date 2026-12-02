#! /usr/bin/env User/mengkjin/workspace/learndl/.venv/bin/python
# author: jinmeng
# date: 2026-04-12
# description: Update Context Library
# content: Scans context docs and outputs a targeted update brief. Run after source changes or when a doc mistake is found. Does not rewrite docs itself — outputs what to re-read and which STALE markers were found.
# email: True
# mode: shell
# parameters:
#   mode :
#       type : [changed, git, doc, stale, all]
#       desc : "changed=check specific files, git=auto-detect via git diff, doc=force-refresh one doc, stale=scan STALE markers, all=refresh everything"
#       required : True
#   target :
#       type : str
#       desc : "changed mode: comma-separated changed file paths (e.g. src/data/handler.py,src/data/block.py); doc mode: path to context doc (e.g. doc/modules/data_pipeline.md)"
#       required : False
#   since_commit :
#       type : str
#       desc : "git mode only: commit ref to diff against (default HEAD~1)"
#       default : HEAD~1
#       required : False


"""List project documents that need review after source changes.

Run from the repository root with the project environment. For example::

    uv run --frozen python scripts/0_check/.2_update_context.py --mode changed --target src/data/loader/trade_data.py
    uv run --frozen python scripts/0_check/.2_update_context.py --mode git --since_commit HEAD~1
    uv run --frozen python scripts/0_check/.2_update_context.py --mode doc --target doc/modules/data_pipeline.md
    uv run --frozen python scripts/0_check/.2_update_context.py --mode stale
    uv run --frozen python scripts/0_check/.2_update_context.py --mode all

Add an inline `<!-- STALE: reason -->` to flag a section for review. The script
reports source paths and markers for the maintainer to review.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import yaml

from src.proj import Logger
from src.proj.util.script import ScriptTool

ROOT = Path(__file__).resolve().parents[2]      # project root
INDEX_PATH = ROOT / 'doc' / '_index.yaml'
STALE_RE = re.compile(r'<!--\s*STALE\s*:\s*(.*?)\s*-->', re.IGNORECASE)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_index() -> list[dict[str, Any]]:
    with open(INDEX_PATH , encoding='utf-8') as f:
        index = yaml.safe_load(f) or []
    for entry in index:
        doc_path = ROOT / entry['doc']
        if not doc_path.is_file():
            raise FileNotFoundError(f'{INDEX_PATH}: missing indexed document {doc_path}')
    return index

def files_to_affected_docs(changed: list[str], index: list[dict]) -> list[tuple[dict, list[str]]]:
    """Return (entry, matched_files) for each doc whose sources: overlap the changed list."""
    results = []
    for entry in index:
        sources = [s.rstrip('/') for s in entry.get('sources', [])]
        matched = [
            cf for cf in changed
            if any(cf == s or cf.startswith(s + '/') for s in sources)
        ]
        if matched:
            results.append((entry, matched))
    return results

def scan_stale(doc_path: Path) -> list[tuple[int, str]]:
    """Return (line_number, reason) for every <!-- STALE: ... --> marker in a doc."""
    markers = []
    for line_number, line in enumerate(doc_path.read_text(encoding='utf-8').splitlines(), 1):
        for match in STALE_RE.finditer(line):
            markers.append((line_number, match.group(1).strip()))
    return markers

def print_brief(entry: dict, reason: str,
                changed: list[str] | None = None,
                stale: list[tuple[int, str]] | None = None) -> None:
    doc      = entry['doc']
    sources  = entry.get('sources', [])
    sep      = '=' * 60
    Logger.stdout(f'\n{sep}')
    Logger.stdout(f'DOC    : {doc}')
    Logger.stdout(f'REASON : {reason}')
    if changed:
        Logger.stdout('CHANGED FILES:')
        for f in changed:
            Logger.stdout(f'  - {f}')
    Logger.stdout('SOURCE PATHS TO RE-READ:')
    for s in sources:
        Logger.stdout(f'  - {s}')
    if stale:
        Logger.stdout('STALE MARKERS:')
        for lineno, note in stale:
            Logger.stdout(f'  - line {lineno}: {note}')
    Logger.stdout(f'ACTION : Re-explore the source paths above and rewrite the relevant')
    Logger.stdout(f'         sections of {doc}. Add or remove <!-- STALE --> markers as needed.')

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

@ScriptTool('update_context')
def main(mode: str | None = None,
         target: str | None = None,
         since_commit: str = 'HEAD~1',
         **kwargs) -> None:

    assert mode is not None, 'mode is required'
    index = load_index()

    # ── changed ──────────────────────────────────────────────────────────
    if mode == 'changed':
        assert target, "mode='changed' requires target (comma-separated file paths)"
        changed = [f.strip() for f in re.split(r'[,;]', target) if f.strip()]
        affected = files_to_affected_docs(changed, index)

        Logger.stdout(f'\n=== Context Update Brief  ·  mode: changed ===')
        Logger.stdout(f'Input files: {changed}')
        if not affected:
            Logger.stdout('No context docs are affected by these files.')
            return
        for entry, matched in affected:
            print_brief(entry, 'source files changed', matched, scan_stale(ROOT / entry['doc']))

    # ── git ──────────────────────────────────────────────────────────────
    elif mode == 'git':
        try:
            result = subprocess.run(
                ['git', 'diff', '--name-only', since_commit, 'HEAD'],
                capture_output=True, text=True, cwd=ROOT, check=True
            )
            changed = [f.strip() for f in result.stdout.splitlines() if f.strip()]
        except subprocess.CalledProcessError as e:
            Logger.stdout(f'git diff failed: {e.stderr.strip()}')
            return

        Logger.stdout(f'\n=== Context Update Brief  ·  mode: git (since {since_commit}) ===')
        if not changed:
            Logger.stdout(f'No changed files found since {since_commit}.')
            return
        Logger.stdout(f'Changed files ({len(changed)}):')
        for f in changed:
            Logger.stdout(f'  {f}')

        affected = files_to_affected_docs(changed, index)
        if not affected:
            Logger.stdout('No context docs are affected by these changes.')
            return
        for entry, matched in affected:
            print_brief(entry, f'source files changed since {since_commit}', matched,
                        scan_stale(ROOT / entry['doc']))

    # ── doc ──────────────────────────────────────────────────────────────
    elif mode == 'doc':
        assert target, "mode='doc' requires target (path to a context doc)"
        target_norm = target.replace('\\', '/')
        matching = [e for e in index if e['doc'].replace('\\', '/') == target_norm]

        Logger.stdout(f'\n=== Context Update Brief  ·  mode: doc ===')
        if not matching:
            Logger.stdout(f'WARNING: {target} not found in _index.yaml — outputting partial brief.')
            stale = scan_stale(ROOT / target_norm)
            Logger.stdout(f'DOC    : {target}')
            Logger.stdout(f'REASON : Forced refresh requested')
            if stale:
                Logger.stdout('STALE MARKERS:')
                for lineno, note in stale:
                    Logger.stdout(f'  - line {lineno}: {note}')
            Logger.stdout(f'ACTION : Re-explore source code and rewrite {target}.')
            Logger.stdout(f'         Consider adding this doc to doc/_index.yaml.')
            return
        for entry in matching:
            print_brief(entry, 'forced refresh requested',
                        stale=scan_stale(ROOT / entry['doc']))

    # ── stale ─────────────────────────────────────────────────────────────
    elif mode == 'stale':
        Logger.stdout(f'\n=== Context Update Brief  ·  mode: stale ===')
        found = False
        for entry in index:
            markers = scan_stale(ROOT / entry['doc'])
            if markers:
                found = True
                print_brief(entry, 'STALE markers found', stale=markers)
        if not found:
            Logger.stdout('No <!-- STALE: ... --> markers found in any context doc. All clear.')

    # ── all ───────────────────────────────────────────────────────────────
    elif mode == 'all':
        Logger.stdout(f'\n=== Context Update Brief  ·  mode: all ===')
        for entry in index:
            print_brief(entry, 'full refresh requested',
                        stale=scan_stale(ROOT / entry['doc']) or None)

    else:
        Logger.stdout(f"Unknown mode '{mode}'. Choose from: changed, git, doc, stale, all")


if __name__ == '__main__':
    main()
