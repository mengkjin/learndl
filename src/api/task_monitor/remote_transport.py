"""Immutable log ranges with journaled publication and two-stage compaction."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time
from datetime import datetime, timezone
from pathlib import Path

from src.automation.artifact_exchange.share import EXPIRING_TASK_LOGS, RUNTIME_STATE, TASK_LOGS
from src.shared.file_ops import atomic_json

__all__ = ['CHUNK_BYTES', 'ROUND_BYTES', 'RETENTION', 'task_key', 'handoff_path', 'Publisher']

CHUNK_BYTES = 256 * 1024
ROUND_BYTES = 4 * 1024 * 1024
assert TASK_LOGS.retention is not None
RETENTION = TASK_LOGS.retention
_LEGACY_RETENTION = 24 * 3600
_HIDDEN_RETENTION = 24 * 3600


def task_key(task_id: str) -> str:
    return hashlib.sha256(task_id.encode()).hexdigest()


def handoff_path(identity, phase):
    return Path('handoff') / f'{identity}.{phase}.json'


class Publisher:
    def __init__(self, shared: Path, private: Path, host: str, *, cleanup=TASK_LOGS.cleanup):
        self.shared = TASK_LOGS.root(shared) / task_key(host)
        self.private = private / 'remote_monitor'
        self.host = host
        self.route = {route.cleanup: route for route in (TASK_LOGS, EXPIRING_TASK_LOGS)}[cleanup]

    def _finish(self, journal):
        for operation in journal['writes']:
            target = self.shared / operation['target']
            source = self.private / operation['source']
            if operation['immutable'] and target.exists():
                if target.read_bytes() != source.read_bytes():
                    raise ValueError('Immutable log range has conflicting contents')
                continue
            RUNTIME_STATE.publish_bytes(target, source.read_bytes())
        atomic_json(self.private / 'state.json', journal['state'])
        for name in journal['delete']:
            path = self.shared / name
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        for name in journal.get('expired', []):
            EXPIRING_TASK_LOGS.remove(self.shared / name, after='publisher_expiry')
        for name in journal['pending_delete']:
            (self.private / 'pending' / name).unlink(missing_ok=True)
        (self.private / 'journal.json').unlink()
        shutil.rmtree(self.private / 'staging', ignore_errors=True)

    def tick(self, tasks, *, now=None, limits=None, hidden=()):
        now = time.time() if now is None else now
        limits = {} if limits is None else limits
        self.private.mkdir(parents=True, exist_ok=True)
        journal_path = self.private / 'journal.json'
        if journal_path.exists():
            self._finish(json.loads(journal_path.read_text()))
        staging = self.private / 'staging'
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        state_path = self.private / 'state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {'tasks': {}, 'cursor': 0}
        writes, deleted, expired, pending_delete, releases = [], [], [], [], []
        retired = {key: until for key, until in state.get('retired', {}).items() if now < until}
        state['retired'] = retired
        self._staged = {}

        def stage(target, data, immutable=False):
            source = Path('staging') / str(len(writes))
            (self.private / source).write_bytes(data)
            self._staged[str(target)] = self.private / source
            writes.append(dict(target=str(target), source=str(source), immutable=immutable))

        def metadata(target, value):
            data = json.dumps(value, ensure_ascii=False).encode()
            digest = hashlib.sha256(data).hexdigest()
            published = state.setdefault('metadata', {})
            if published.get(str(target)) != digest:
                stage(target, data)
                published[str(target)] = digest

        revised_tasks = set()
        for task in tasks:
            identity = task_key(task['task_id'])
            if identity in retired:
                continue
            record = state['tasks'].setdefault(identity, {'offset': 0, 'generation': 0})
            if 'expires_at' in record:
                # The log path can disappear or move to the spool without changing its published contents.
                before, after = ({k: v for k, v in row.items() if k != 'log'} for row in (record['task'], task))
                if json.dumps(before, sort_keys=True) != json.dumps(after, sort_keys=True):
                    revised_tasks.add(identity)
            record['task'] = task
            record.pop('hidden_since', None)
        for task_id in hidden:
            if (record := state['tasks'].get(task_key(task_id))) is not None:
                record.setdefault('hidden_since', now)
        summaries = []
        keys = sorted(state['tasks'])
        if keys:
            pivot = state['cursor'] % len(keys)
            keys = keys[pivot:] + keys[:pivot]
        budget = ROUND_BYTES
        stamp = datetime.fromtimestamp(now, timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        for identity in keys:
            record = state['tasks'][identity]
            task = record['task']
            directory = Path('tasks') / identity
            pending = self.private / 'pending' / (identity + '.md')
            source = pending if pending.exists() else Path(task['log']) if task.get('log') else None
            expires_at = record.get('expires_at')
            was_finalized = expires_at is not None
            if expires_at is not None and (identity in revised_tasks or self._has_new_output(record, source)):
                # Invalidate the old receipt before considering release. Re-finalize when all new bytes are sent.
                del record['expires_at']
                record.pop('finalized_at', None)
                expires_at = None
            legacy_expiry = expires_at is not None and 'finalized_at' not in record
            if legacy_expiry and expires_at is not None:
                # Existing logs retain their original publication time on upgrade.
                record['finalized_at'] = expires_at - _LEGACY_RETENTION
                record['expires_at'] = record['finalized_at'] + RETENTION
            hidden_since = record.get('hidden_since')
            due = record.get('expires_at', float('inf')) <= now
            hidden_expired = expires_at is None and hidden_since is not None and hidden_since + _HIDDEN_RETENTION <= now
            receipt = None
            manifest = directory / 'manifest.json'
            if due and self.route.cleanup == 'receiver_archive' and record.get('cleanup') == self.route.cleanup:
                expected = state.get('metadata', {}).get(str(manifest))
                if expected:
                    document = TASK_LOGS.document(self.shared / handoff_path(identity, 'received'))
                    if document == {'manifest_sha256': expected}:
                        receipt = document
            if receipt or hidden_expired or (due and self.route.cleanup == 'publisher_expiry'):
                if receipt:
                    releases.append((handoff_path(identity, 'released'), receipt))
                elif hidden_expired:
                    deleted.append(str(directory))
                else:
                    expired.append(str(directory))
                pending_delete.extend([identity + '.md', identity + '.json'])
                del state['tasks'][identity]
                state.get('metadata', {}).pop(str(manifest), None)
                if not hidden_expired:
                    retired[identity] = now + 120  # Covers collector overlap and repeated backlog ticks.
                continue
            if hidden_since is not None and expires_at is None:
                # Retain its output briefly in case a distinct scheduler phase returns.
                continue
            # Adopt v1 volumes as immutable historical ranges, including its partial last volume.
            if 'segments' not in record:
                record['segments'] = []
                histories = record.get('previous', []) + [record]
                for history in histories:
                    for start in range(0, history['offset'], CHUNK_BYTES):
                        record['segments'].append(dict(generation=history['generation'], start=start,
                            end=min(start + CHUNK_BYTES, history['offset']), kind='sealed',
                            file=f"{history['generation']}-{start // CHUNK_BYTES:08d}.bin"))
                record.pop('preview', None)
                record.pop('preview_mtime', None)
            active = task['status'] in ('starting', 'running')
            if expires_at is None and source and source.is_file():
                with source.open('rb') as stream:
                    stat = os.fstat(stream.fileno())
                    source_identity = [stat.st_dev, stat.st_ino]
                    if not record.get('identity') and not record['offset'] and not record.get('previous'):
                        record['gap'] = False
                    if record.get('identity') not in (None, source_identity) or stat.st_size < record['offset']:
                        record.setdefault('previous', []).append(dict(generation=record['generation'], offset=record['offset']))
                        record.update(generation=record['generation'] + 1, offset=0, gap=True)
                    record['identity'] = source_identity
                    stream.seek(record['offset'])
                    target = min(stat.st_size, limits.setdefault((identity, record['generation']), stat.st_size))
                    available = min(target - record['offset'], budget,
                                    max(CHUNK_BYTES, ROUND_BYTES // max(1, len(keys))))
                    while available:
                        data = stream.read(min(available, CHUNK_BYTES))
                        if not data:
                            break
                        start = record['offset']
                        end = start + len(data)
                        filename = f"{record['generation']}-{start:016d}-{end:016d}-{stamp}.bin"
                        stage(directory / filename, data, True)
                        record['segments'].append(dict(generation=record['generation'], start=start,
                            end=end, kind='sealed' if len(data) == CHUNK_BYTES else 'raw', file=filename))
                        record['offset'] = end
                        record['output_at'] = stat.st_mtime
                        budget -= len(data)
                        available -= len(data)
                    record.update(size=stat.st_size, complete=record['offset'] == stat.st_size)
            elif not active and not record.get('expires_at'):
                if not was_finalized or not record.get('identity'):
                    record.update(gap=True, size=record['offset'])
                record['complete'] = True
            finalizing = not active and record.get('complete') and 'expires_at' not in record
            if finalizing:
                record.update(finalized_at=now, expires_at=now + RETENTION)
            if not record.get('expires_at') or finalizing:
                self._compact(record, directory, stage, deleted)
            summary = dict(task)
            summary.update(key=identity, generation=record['generation'], offset=record['offset'],
                           size=record.get('size', 0), complete=record.get('complete', False),
                           output_at=record.get('output_at'), gap=record.get('gap', False),
                           previous=record.get('previous', []), expires_at=record.get('expires_at'),
                           segments=record['segments'], version=2)
            summary.pop('log', None)
            cleanup = self.route.cleanup if record.get('expires_at') is not None else None
            if cleanup:
                summary['cleanup'] = cleanup
            if (expires_at is None or legacy_expiry or cleanup != record.get('cleanup')
                    or str(manifest) not in state.get('metadata', {})):
                metadata(manifest, summary)
                record['cleanup'] = cleanup
            summaries.append(summary)
        summaries.sort(key=lambda task: task['key'])
        index_tasks = [{name: value for name, value in task.items() if name in
                       {'task_id', 'script', 'cmd', 'status', 'start_time', 'end_time', 'key', 'phase', 'pid_alive',
                        'linked_ids', 'expires_at', 'cleanup'}}
                       for task in summaries]
        metadata(Path('index.json'), dict(version=2, host=self.host, tasks=index_tasks))
        for path, receipt in releases:
            stage(path, json.dumps(receipt).encode())
        metadata(Path('heartbeat.json'), dict(sampled_at=now))
        state['cursor'] += 1
        state['collected_at'] = now
        state['run_links'] = True
        journal = dict(state=state, writes=writes, delete=deleted, expired=expired, pending_delete=pending_delete)
        atomic_json(journal_path, journal)
        self._finish(journal)
        return dict(version=2, host=self.host, sampled_at=now, tasks=summaries)

    @staticmethod
    def _has_new_output(record, source):
        if source is None:
            return False
        try:
            info = source.stat()
        except FileNotFoundError:
            return False
        return stat.S_ISREG(info.st_mode) and (
            record.get('identity') != [info.st_dev, info.st_ino] or record['offset'] != info.st_size
        )

    def _compact(self, record, directory, stage, deleted):
        segments = record['segments']
        raw = [s for s in segments if s['kind'] == 'raw']
        protected = {s['file'] for s in raw[-3:]}
        def merge(candidates, kind):
            data = b''.join(self._staged_path(directory / part['file']).read_bytes() for part in candidates)
            first, last = candidates[0], candidates[-1]
            filename = f"{first['generation']}-{first['start']:016d}-{last['end']:016d}-merged.bin"
            stage(directory / filename, data, True)
            merged = dict(generation=first['generation'], start=first['start'], end=last['end'],
                          kind=kind, file=filename)
            position = segments.index(first)
            for candidate in candidates:
                segments.remove(candidate)
                deleted.append(str(directory / candidate['file']))
            segments.insert(position, merged)

        # Pack raw fragments first. Intermediate fragments then participate in size compaction.
        for raw_only in (True, False):
            candidates = []
            size = 0
            for segment in list(segments):
                eligible = segment['kind'] == 'raw' if raw_only else segment['kind'] != 'sealed'
                if not eligible or segment['file'] in protected:
                    candidates, size = [], 0
                    continue
                if candidates and (candidates[-1]['end'] != segment['start'] or
                                   candidates[-1]['generation'] != segment['generation']):
                    candidates, size = [], 0
                candidates.append(segment)
                size += segment['end'] - segment['start']
                if size >= CHUNK_BYTES or (raw_only and len(candidates) >= 64):
                    merge(candidates, 'sealed' if size >= CHUNK_BYTES else 'intermediate')
                    candidates, size = [], 0

    def _staged_path(self, target):
        # Resolve an in-flight immutable range without opening the source log again.
        return self._staged.get(str(target), self.shared / target)
