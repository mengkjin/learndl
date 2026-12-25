"""Resolve a worklist's author from local Orca history without exposing chat IDs in Git."""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import TypedDict

import yaml

from src.proj import PATH

__all__ = ['Origin', 'discover', 'check_thread']


class Origin(TypedDict):
    session: str
    workspace: str
    thread: str
    evidence: str


def _search(*args: str) -> dict:
    cli = os.environ.get('ORCA_CLI_COMMAND')
    if not cli:
        raise ValueError('Orca CLI unavailable')
    result = subprocess.run([cli, 'search', *args, '--environment', 'local', '--json'],
                            text=True, capture_output=True, timeout=15)
    data = json.loads(result.stdout)
    if not data.get('ok'):
        raise ValueError('Orca history query failed')
    return data['result']


def _index() -> None:
    index = _search('--index-status')
    if not index.get('enabled') or index.get('phase') != 'current' or index.get('filesFailed') or index.get('degradedRoots'):
        raise ValueError('Orca history unavailable or incomplete')


def _hits(query: str, *, recent: bool = False) -> list[dict]:
    result = _search('--query', query, '--path', str(PATH.main), '--scope', 'conversation', '--agent', 'codex',
                     '--limit', '100', *(['--fresh'] if recent else []))
    if not recent and (result['page']['hasMore'] or any(result['truncated'].values())):
        raise ValueError('Incomplete history results')
    return [hit for hit in result['hits'] if hit['cwd'] == str(PATH.main) and hit['agent'] == 'codex'
            and hit['evidence']['role'] == 'assistant']


def _text(hit: dict) -> str:
    return hit['evidence']['snippet'].replace('[[', '').replace(']]', '')


def check_thread(session: str, workspace: str, thread: str, entries: list[dict]) -> None:
    """A chat ID survives /clear. Require a recent live message on the original provider thread."""
    _index()
    messages = [entry['text'] for entry in entries if entry.get('role') == 'assistant'
                and len(entry.get('text', '')) >= 40]
    for message in reversed(messages[-3:]):
        phrase = message[:60].strip()
        if len(phrase) < 30:
            continue
        matched = {hit['sessionId'] for hit in _hits(phrase, recent=True)
                   if hit.get('structuredSession') == {'sessionId': session, 'workspaceId': workspace}
                   and phrase in _text(hit)}
        if matched:
            if matched == {thread}:
                return
            break
    raise ValueError('Original provider conversation not confirmed')


def _git(*args: str) -> bytes:
    return subprocess.check_output(['git', '--no-optional-locks', '-C', str(PATH.main), *args],
                                   stderr=subprocess.DEVNULL, timeout=15)


def _plan(raw: bytes) -> dict:
    doc = yaml.safe_load(raw)
    # Admission gates can be added after the experiments have been submitted.
    return {k: v for k, v in doc.items() if k not in ('min_code_version', 'after_maintenance')}


def _commits(name: str, commit: str, digest: str) -> list[tuple[str, int]]:
    if not re.fullmatch(r'[a-f0-9]{40}', commit) or Path(name).name != name or not name:
        raise ValueError('Invalid worklist revision')
    path = (PATH.sched_worklists / (name + '.yaml')).relative_to(PATH.main).as_posix()
    raw = _git('show', f'{commit}:{path}')
    if sha256(raw).hexdigest() != digest:
        raise ValueError('Uncommitted worklist or local Git mismatch')
    created = int(_git('show', '-s', '--format=%ct', commit))
    matches = [(commit, created)]
    # An architecture branch can import an identical worklist from another local branch.
    history = _git('log', '--all', '-12', '--format=%H %ct', '--', path).decode()
    for line in history.splitlines():
        sha, stamp = line.split()
        if sha == commit or int(stamp) > created:
            continue
        try:
            prior = _git('show', f'{sha}:{path}')
        except subprocess.CalledProcessError:
            continue
        if (prior == raw and created - int(stamp) <= 86400) or (
                _git('log', '-1', '--format=%H', commit + '^', '--', path).decode().strip() == sha
                and _plan(prior) == _plan(raw)):
            matches.append((sha, int(stamp)))
    return matches


def _author(hit: dict, commit: str, stamp: int, name: str) -> Origin | None:
    short = commit[:8]
    text = _text(hit)
    when = datetime.fromisoformat(hit['evidence']['timestamp']).timestamp()
    if (not 0 <= when - stamp <= 900 or not re.search(rf'(?<![a-f0-9]){short}(?![a-f0-9])', text)
            or not re.search(r'已.{0,50}(?:提交|推送)|提交号|提交为|提交到本地', text)):
        return None
    # Older compacted transcripts can retain the exact creation announcement only.
    announced = f'worklists/{name}.yaml' in text and bool(re.search('创建|加入|新增|已将|等待服务器调度', text))
    if not announced:
        source = hit.get('source', {})
        if source.get('presence') != 'present' or not source.get('filePath'):
            raise ValueError('Commit transcript unavailable')
        path = Path(source['filePath'])
        if (path.is_symlink() or path.suffix != '.jsonl' or hit['sessionId'] not in path.name
                or not path.resolve().is_relative_to(Path.home())):
            raise ValueError('Unverified Codex transcript')
        if not _receipt(path, short, stamp, hit['sessionId']):
            raise ValueError('Submission mentioned but missing matching commit receipt')
    chat = hit.get('structuredSession')
    if not chat or not chat['workspaceId'].endswith('::' + str(PATH.main)):
        return None
    return Origin(session=chat['sessionId'], workspace=chat['workspaceId'], thread=hit['sessionId'],
                  evidence='commit ' + short)


def _receipt(path: Path, short: str, stamp: int, thread: str) -> bool:
    """Read only the candidate's commit tool invocation and corresponding Git receipt."""
    calls = set()
    with path.open('rb') as stream:
        header = json.loads(stream.readline())
        if (header['type'] != 'session_meta' or header['payload']['id'] != thread
                or header['payload']['cwd'] != str(PATH.main)):
            return False
        for line in stream:
            if b'git commit' not in line and short.encode() not in line:
                continue
            record = json.loads(line)
            if record['type'] != 'response_item' or abs(datetime.fromisoformat(record['timestamp']).timestamp() - stamp) > 300:
                continue
            item = record['payload']
            if item['type'] in ('custom_tool_call', 'function_call') and 'git commit' in (
                    item.get('input') or item.get('arguments', '')):
                calls.add(item['call_id'])
            if (item['type'] in ('custom_tool_call_output', 'function_call_output') and item['call_id'] in calls
                    and re.search(rf'\[[^\]\s]+ {short}\]', str(item.get('output')))):
                return True
    return False


def discover(name: str, commit: str, digest: str) -> Origin:
    """A complete search without a usable author selects a separate chat, never a guessed one."""
    _index()
    commits = _commits(name, commit, digest)
    for sha, stamp in commits:
        candidates = [origin for hit in _hits(sha[:8]) if (origin := _author(hit, sha, stamp, name))]
        if len(candidates) > 1:
            raise ValueError('Multiple possible originating conversations')
        if candidates:
            return candidates[0]
    if time.time() < commits[0][1] + 900:
        raise ValueError('Waiting for the submission reply to enter history')
    return Origin(session='', workspace='', thread='', evidence='none: no verified creator in history')
