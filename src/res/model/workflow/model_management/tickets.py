"""Persist model management tickets and exchange authenticated requests and receipts."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import hmac
import json
from pathlib import Path
import re
import subprocess
from uuid import uuid4

import portalocker

from src.automation.artifact_exchange.core import Config, locked, sandboxed
from src.automation.console import logger
from src.automation.artifact_exchange.model_builds import load
from src.shared.file_ops import atomic_json, real_tree
from src.shared.model_provenance import validate_build

from .inventory import ModelManagementContext
from .planning import renamed_model, same_model_type
from .server_operations import apply_ticket
from .policy import validate_confirmation

__all__ = ['TicketStore', 'TicketPeer', 'service_tick']

OPERATIONS = {'archive', 'restore_archive', 'rename', 'renumber', 'pause', 'enable', 'retire', 'purge'}
LIMIT = 16_384
ID = re.compile(r'[0-9a-f]{32}')


class TicketPeer:
    """Explicit bilateral trust, with optional OpenSSH alias on the receiver."""

    def __init__(self, config: Config):
        if not config.enabled or sandboxed():
            raise ValueError('Model tickets require enabled Artifact Exchange')
        path = real_tree(config.state / 'model_ticket_peer.json')
        if not path.is_file():
            raise ValueError('Model ticket pairing has not been configured')
        if path.stat().st_mode & 0o077:
            raise ValueError('Model ticket pairing file must be private (0600)')
        peer = load(path, {})
        self.client = peer['client']
        self.server = peer['server']
        self.key = bytes.fromhex(peer['key'])
        self.ssh = peer.get('ssh_alias')
        if (self.client == self.server or len(self.key) != 32
                or config.source_host != (self.client if config.role == 'receiver' else self.server)):
            raise ValueError('Model ticket pairing does not match this computer')
        if self.ssh and not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', self.ssh):
            raise ValueError('Invalid SSH alias')

    def envelope(self, kind: str, payload: dict) -> dict:
        body = {'version': 1, 'kind': kind, 'client': self.client, 'server': self.server, 'payload': payload}
        tag = hmac.new(self.key, json.dumps(body, sort_keys=True).encode(), sha256).hexdigest()
        return body | {'tag': tag}

    def verify(self, kind: str, envelope: dict) -> dict:
        payload = envelope['payload']
        expected = self.envelope(kind, payload)
        if (not isinstance(envelope.get('tag'), str) or not hmac.compare_digest(expected['tag'], envelope['tag'])
                or expected != envelope):
            raise ValueError('Model ticket signature, direction or version is invalid')
        if not ID.fullmatch(payload['id']) or payload['host'] != self.server:
            raise ValueError('Model ticket identity is invalid')
        return payload


def _time():
    return datetime.now(timezone.utc).isoformat()


def _read_envelope(path: Path):
    with real_tree(path).open('rb') as stream:
        return json.loads(stream.read(LIMIT + 1)) if path.stat().st_size <= LIMIT else {}


def _publish(path: Path, envelope: dict) -> None:
    """Repair a missing, stale or partially synchronized mailbox entry."""
    try:
        if _read_envelope(path) == envelope:
            return
    except (FileNotFoundError, ValueError):
        pass
    atomic_json(path, envelope)


def _current_receipt(peer: TicketPeer, saved: dict) -> dict:
    # Only private, server-committed records are eligible for re-signing.
    current = peer.envelope('receipt', saved['payload'])
    if any(saved.get(key) != current[key] for key in ('version', 'kind', 'client', 'server')):
        raise ValueError('Saved ticket receipt belongs to another pairing')
    return current


class TicketStore:
    """Save drafts privately and accept only confirmed operations on the wire."""

    def __init__(self, config: Config, context=None):
        self.context = context
        self.config = config
        self.state = real_tree(config.state / 'model_tickets')
        self.share = real_tree(config.shared_root / 'model_tickets')

    def list(self):
        rows = [load(path, {}) for path in (self.state / 'outbox').glob('*.json')]
        return sorted((row for row in rows if row),
                      key=lambda row: (row.get('confirmed_at', row['created_at']), row['id']))

    def status_by_build(self):
        summaries = {}
        if self.config.role == 'receiver':
            try:
                peer = TicketPeer(self.config)
                path = real_tree(self.share / 'catalog.json')
                if path.is_file() and path.stat().st_size < 8 * 1024**2:
                    data = peer.verify('catalog', load(path, {}))
                    for fp, info in data['rows'].items():
                        summaries[peer.server, fp] = dict(info, observed_at=data['at'])
            except (OSError, ValueError, KeyError, TypeError):
                pass
        for row in self.list():
            if row['status'] == 'draft':
                continue
            info = summaries.setdefault((row['host'], row['fingerprint']), {})
            info['last_ticket'] = row
            if row['status'] == 'succeeded':
                info['last_success'] = row['id']
                if info.get('observed_at', '') < row['finished_at']:
                    result = row['result']
                    info.update(server_name=result['name'], server_archived=result['archived'],
                                retired_at=result.get('retired_at'), paused=result.get('paused', False),
                                auto_status='inactive' if result['archived'] else
                                'paused' if result.get('paused') else 'unknown',
                                server_bytes=result.get('server_bytes'), snapshot_bytes=result.get('snapshot_bytes'))
        return summaries

    def paired_server(self):
        if self.config.role == 'receiver':
            try:
                return TicketPeer(self.config).server
            except (OSError, ValueError, KeyError):
                return None
        return None

    def create(self, row: dict, operation: str, value: str, include_snapshot: bool, *, count: int = 1):
        peer = TicketPeer(self.config)
        if (self.config.role != 'receiver' or not row['external'] or row['host'] != peer.server
                or operation not in OPERATIONS):
            raise ValueError('Select a server build from the paired source')
        validate_build({'name': row['build'], 'fingerprint': row.get('fingerprint') or ''})
        if row.get('preview_only') or not isinstance(value, str) or len(value) > 500:
            raise ValueError('Invalid model ticket details')
        if operation == 'archive' and not include_snapshot:
            raise ValueError('Use retirement for a compact archive')
        if operation in ('retire', 'purge') and not value.strip():
            raise ValueError('A reason is required')
        if operation == 'purge' and count != 1:
            raise ValueError('Delete one build at a time')
        name = row.get('server_name') or row['source_name']
        if operation in ('rename', 'renumber'):
            target = renamed_model(name, operation, value)
        elif operation == 'restore_archive':
            target = renamed_model(name, 'rename', value) if value else name
        else:
            target = name
        if not same_model_type(name, target):
            raise ValueError('The proposed model name changes its type or framework')
        status = self.status_by_build().get((row['host'], row['fingerprint']), {})
        if status.get('server_name', name) != name or status.get('last_success') != row.get('last_success'):
            raise ValueError('Server build changed. Refresh the model list.')
        request = {'id': uuid4().hex, 'host': peer.server, 'build': row['build'], 'fingerprint': row['fingerprint'],
                   'operation': operation, 'name': name, 'target': target, 'value': value,
                   'include_snapshot': include_snapshot, 'created_at': _time(),
                   'prior_ticket': status.get('last_success')}
        if operation in ('retire', 'purge'):
            request.update(count=count, include_snapshot=False)
        record = request | {'status': 'draft'}
        with locked(self.config, 'model_tickets_client'):
            atomic_json(self.state / 'outbox' / (request['id'] + '.json'), record)
        return record

    def confirm(self, ticket_id: str, confirmation: str = ''):
        TicketPeer(self.config)
        if self.config.role != 'receiver' or not ID.fullmatch(ticket_id):
            raise ValueError('Invalid model ticket')
        with locked(self.config, 'model_tickets_client'):
            path = self.state / 'outbox' / (ticket_id + '.json')
            record = load(path)
            if not record:
                raise ValueError('Model ticket was not found')
            if record['status'] != 'draft':
                return record
            related = [r for r in self.list() if r['fingerprint'] == record['fingerprint']]
            if any(r['status'] == 'queued' for r in related):
                raise ValueError('Wait for the current ticket on this build to finish')
            latest = next((r['id'] for r in reversed(related) if r['status'] == 'succeeded'), None)
            if latest != record['prior_ticket']:
                raise ValueError('This build changed since the draft was created. Create a new ticket.')
            if record['operation'] in ('retire', 'purge'):
                record['confirmation'] = confirmation
            validate_confirmation(record)
            record.update(status='queued', confirmed_at=_time())
            atomic_json(path, record)
            return record

    def receive(self, peer: TicketPeer, envelope: dict) -> dict | None:
        """Register a confirmed delivery and return its existing signed receipt."""
        if self.config.role != 'publisher':
            raise ValueError('This host does not execute model tickets')
        request = peer.verify('request', envelope)
        if (request['operation'] not in OPERATIONS or not request['confirmed_at']
                or not isinstance(request['include_snapshot'], bool)):
            raise ValueError('Invalid confirmed model ticket')
        validate_build({'name': request['build'], 'fingerprint': request['fingerprint']})
        name = request['id'] + '.json'
        pending = self.state / 'inbox' / name
        with locked(self.config, 'model_tickets_inbox'):
            saved = load(self.state / 'completed' / name)
            if saved:
                receipt = _current_receipt(peer, saved)
                if receipt['payload']['request'] != request:
                    raise ValueError('Ticket ID reused with different content')
                return receipt
            previous = load(pending)
            if previous and any(previous.get(key) != envelope[key] for key in envelope if key != 'tag'):
                raise ValueError('Ticket ID reused with different content')
            if previous != envelope:
                atomic_json(pending, envelope)
            return None

    def client_tick(self, peer: TicketPeer):
        with locked(self.config, 'model_tickets_client'):
            for record in self.list():
                if record['status'] != 'queued':
                    continue
                request = {key: value for key, value in record.items() if key != 'status'}
                envelope = peer.envelope('request', request)
                name = request['id'] + '.json'
                receipt_path = self.share / 'receipts' / name
                if receipt_path.is_file():
                    try:
                        self._accept(peer, request, _read_envelope(receipt_path))
                    except (OSError, ValueError, TypeError, KeyError):
                        pass
                    else:
                        continue
                if (self.config.shared_root / '.stfolder').exists():
                    try:
                        _publish(real_tree(self.share / 'requests' / name), envelope)
                    except (OSError, ValueError):
                        pass  # The SSH path remains independently available.
                if peer.ssh:
                    try:
                        result = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                                                 '-o', 'ConnectTimeout=4', '--', peer.ssh],
                                                input=json.dumps(envelope), capture_output=True, text=True,
                                                timeout=8, check=True)
                        if result.stdout.strip():
                            self._accept(peer, request, json.loads(result.stdout))
                    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
                        continue

    def _accept(self, peer: TicketPeer, request: dict, envelope: dict):
        receipt = peer.verify('receipt', envelope)
        if receipt['request'] != request or receipt['status'] not in ('succeeded', 'rejected'):
            raise ValueError('Model ticket receipt does not match the confirmed request')
        if receipt['status'] == 'succeeded' and request['operation'] == 'purge':
            from .receiver import delete_received

            if not receipt['result'].get('deleted'):
                raise ValueError('Missing deletion receipt')
            try:
                delete_received(self.config, request, self.context)
            except (OSError, ValueError, portalocker.exceptions.LockException) as exc:
                logger.error(f"Local deletion for ticket {request['id']} remains pending: {exc}")
                return
        atomic_json(self.state / 'outbox' / (request['id'] + '.json'),
                    request | {key: receipt[key] for key in ('status', 'finished_at', 'result', 'error')})

    def server_tick(self, peer: TicketPeer, context: ModelManagementContext):
        try:
            have_share = (self.config.shared_root / '.stfolder').is_dir()
            incoming = sorted((self.share / 'requests').glob('*.json')) if have_share else []
        except OSError:
            have_share, incoming = False, []
        for path in incoming:
            try:
                self.receive(peer, _read_envelope(path))
            except (OSError, ValueError, TypeError, KeyError):
                continue
        with locked(self.config, 'model_tickets_executor'):
            for path in sorted((self.state / 'inbox').glob('*.json')):
                existing = self.state / 'completed' / path.name
                if existing.is_file():
                    path.unlink(missing_ok=True)
                    continue
                try:
                    request = peer.verify('request', load(path, {}))
                    if path.stem != request['id']:
                        raise ValueError('Filename differs from the ticket ID')
                except (ValueError, TypeError, KeyError, OSError) as exc:
                    logger.error(f'Skipping pending model ticket {path.stem}: {exc}')
                    continue
                try:
                    with portalocker.Lock(str(context.state / 'operations.lock'), timeout=0):
                        if context.instance_lock is None:
                            result = apply_ticket(context, request, self.state / 'builds')
                        else:
                            with portalocker.Lock(str(context.instance_lock), timeout=0):
                                result = apply_ticket(context, request, self.state / 'builds')
                    status, error = 'succeeded', ''
                except (BlockingIOError, portalocker.exceptions.LockException):
                    continue
                except (ValueError, AssertionError, FileExistsError) as exc:
                    status, result, error = 'rejected', {}, str(exc)
                except OSError as exc:
                    logger.error(f'Model ticket {request["id"]} remains pending: {exc}')
                    continue
                receipt = peer.envelope('receipt', {'id': request['id'], 'host': request['host'],
                                        'request': request, 'status': status, 'error': error,
                                        'result': result, 'finished_at': _time()})
                atomic_json(existing, receipt)
                path.unlink(missing_ok=True)
            if have_share:
                for completed in (self.state / 'completed').glob('*.json'):
                    try:
                        receipt = _current_receipt(peer, load(completed, {}))
                        _publish(real_tree(self.share / 'receipts' / completed.name), receipt)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        logger.error(f'Model ticket receipt {completed.stem} awaits delivery: {exc}')


def service_tick(config: Config, context: ModelManagementContext | None = None):
    store, peer = TicketStore(config, context), TicketPeer(config)
    if context is not None:
        context.state.mkdir(parents=True, exist_ok=True, mode=0o700)
    if config.role == 'receiver':
        store.client_tick(peer)
        if context is not None:
            from .receiver import migrate_copies

            migrate_copies(context)
    elif context is not None:
        store.server_tick(peer, context)
        if (config.shared_root / '.stfolder').is_dir():
            from .policy import catalog

            path = real_tree(store.share / 'catalog.json')
            if not path.exists() or datetime.now(timezone.utc).timestamp() - path.stat().st_mtime > 600:
                payload = dict(id=uuid4().hex, host=peer.server, at=_time(),
                               rows=catalog(context, store.state / 'builds'))
                _publish(path, peer.envelope('catalog', payload))
    else:
        raise ValueError('Server model ticket execution requires a model context')
