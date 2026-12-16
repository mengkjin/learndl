"""Persist authenticated operations and use the same receipt over SSH and Syncthing."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing, nullcontext
import json
from pathlib import Path
import sqlite3
from subprocess import TimeoutExpired, run
from time import time
from typing import Literal, NotRequired, TypedDict

from src.ops.artifact_exchange.core import Config
from src.ops.artifact_exchange.share import RUNTIME_STATE
from src.ops.console import logger
from src.ops.scheduling.host_status import FILENAME, host_directory, read_host_status
from src.shared.file_ops import atomic_bytes, atomic_json, real_tree

from .protocol import (OPERATIONS, Pairing, ProtocolError, Receipt, Request, canonical, channel_key,
                       identifier, load_json, new_request, publisher_pairings, read_message, request_actor, request_digest,
                       verify_receipt, verify_request, within_receipt_window)

__all__ = ['Delivery', 'InvalidSubmission', 'OperationsClient', 'accept', 'mailbox_tick', 'receipt_database']

_WIRE = 'remote_operations'
_TRANSPORT_TIMEOUT = 8


class InvalidSubmission(ProtocolError):
    """Request validation failed before reserving the outbox or invoking any transport."""


class Delivery(TypedDict):
    request_id: str
    host: str
    channel: Literal['ssh', 'ticket']
    status: Literal['pending', 'uncertain', 'denied', 'received', 'expired', 'local']
    receipt: Receipt | None
    retry_channels: tuple[str, ...]
    reason: NotRequired[str]
    local_report: NotRequired[dict | None]
    training_deliveries: NotRequired[list[dict[str, object]]]


def _root(config: Config) -> Path:
    return real_tree(config.state / _WIRE)


def _mailbox(config: Config, peer: Pairing) -> Path:
    return real_tree(config.shared_root / _WIRE / channel_key(peer))


def receipt_database(config: Config) -> Path:
    """Expose the private database location for the backup owner."""
    return real_tree(_root(config) / 'receipts.sqlite')


def _inspect(config: Config, now: float) -> tuple[Literal['succeeded', 'unavailable'], dict[str, object]]:
    path = host_directory(config.shared_root, config.source_host) / FILENAME
    snapshot = read_host_status(path, host=config.source_host, now=now)
    if snapshot is None or now - snapshot['sampled_at'] > 180:
        return 'unavailable', {'code': 'host_snapshot_unavailable'}
    return 'succeeded', dict(snapshot)


def _lookup(config: Config, peer: Pairing, request: Request) -> dict[str, object]:
    """An authenticated lookup cannot initialize a ledger or dispatch a request."""
    database = receipt_database(config)
    digest = request_digest(request)
    if database.is_file():
        with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True, timeout=2)) as db:
            row = db.execute(
                'SELECT digest,receipt FROM remote_receipt WHERE actor=? AND request_id=?',
                (request['actor'], request['id']),
            ).fetchone()
        if row is not None:
            if row[0] != digest:
                raise ProtocolError('Request identity already has different content')
            return peer.sign('receipt', json.loads(row[1]))
    return peer.sign('missing', {'id': request['id'], 'request_digest': digest})


def _ssh(alias: str, envelope: dict[str, object]):
    return run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                '-o', 'ConnectTimeout=4', alias, 'learndl-remote-operations'],
               input=canonical(envelope), capture_output=True, timeout=_TRANSPORT_TIMEOUT, check=False)


def accept(config: Config, envelope: Mapping[str, object], *, now: float | None = None,
           route: Literal['ssh', 'ticket'] = 'ssh', guard_checkout: bool = False) -> dict[str, object]:
    """Authenticate and deduplicate before taking any operation-specific action."""
    if config.role != 'publisher':
        raise ProtocolError('Remote requests require the publisher role')
    peer = Pairing.load(config, actor=request_actor(envelope))
    if route == 'ssh' and envelope.get('kind') == 'lookup':
        return _lookup(config, peer, verify_request(peer, envelope, kind='lookup'))
    request = verify_request(peer, envelope)
    if route == 'ticket' and not OPERATIONS[request['operation']].backup_channel:
        raise ProtocolError('Operation requires the online channel')
    current = time() if now is None else now
    digest = request_digest(request)
    database = receipt_database(config)
    if not database.is_file() and not within_receipt_window(request, current):
        raise ProtocolError('Request expired or clock unsupported')
    database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lease_directory: Path | None = None
    if guard_checkout and request['operation'] in (
        'training.submit', 'training.status', 'research.pause', 'research.resume', 'stop.preview', 'analysis.ic', 'diagnostic.collect',
    ):
        from src.ops.scheduling.config import runtime_dir

        lease_directory = runtime_dir()
        lease_directory.mkdir(parents=True, exist_ok=True)
    from src.ops.version_patch import code_lease
    with (code_lease(lease_directory, shared=True) if lease_directory is not None else nullcontext()), closing(sqlite3.connect(database, timeout=2)) as connection, connection:
        connection.execute('''CREATE TABLE IF NOT EXISTS remote_receipt (
            actor TEXT NOT NULL, request_id TEXT NOT NULL, digest TEXT NOT NULL, receipt TEXT NOT NULL,
            PRIMARY KEY (actor, request_id)
        )''')
        connection.execute('BEGIN IMMEDIATE')
        existing = connection.execute(
            'SELECT digest,receipt FROM remote_receipt WHERE actor=? AND request_id=?',
            (request['actor'], request['id']),
        ).fetchone()
        receipt: Receipt
        if existing is not None:
            if existing[0] != digest:
                raise ProtocolError('Request identity already has different content')
            if request['generation'] != peer.generation:
                raise ProtocolError('Stored receipt belongs to a retired pairing')
            received = json.loads(existing[1])
            return peer.sign('receipt', received)
        if not within_receipt_window(request, current):
            raise ProtocolError('Request expired or clock unsupported')
        state, result = _dispatch(config, peer, request, current, connection)
        receipt = {'id': request['id'], 'request_digest': digest, 'sequence': 1,
                   'state': state, 'recorded_at': current, 'result': result}
        signed = peer.sign('receipt', receipt)
        # Check the wire size before persisting an out-of-band result.
        load_json(canonical(signed))
        connection.execute('INSERT INTO remote_receipt VALUES (?, ?, ?, ?)',
                           (request['actor'], request['id'], digest, canonical(receipt).decode('ascii')))
    return signed


def _dispatch(config: Config, peer: Pairing, request: Request, now: float, database: sqlite3.Connection
              ) -> tuple[Literal['succeeded', 'unavailable', 'rejected'], dict[str, object]]:
    if request['operation'] == 'host.inspect':
        return _inspect(config, now)
    if request['operation'] in ('research.pause', 'research.resume', 'training.submit', 'stop.preview'):
        from src.ops.scheduling.research_pause import installed_compatible

        if not installed_compatible():
            return 'unavailable', {'code': 'scheduler_contract_not_installed'}

    if request['operation'].startswith('training.'):
        from .training import handle

        return handle(config, peer, request, now, database)
    if request['operation'].startswith('research.'):
        from src.ops.scheduling import research_pause

        try:
            if request['operation'] == 'research.status':
                return 'succeeded', research_pause.status(now=now)
            params = request['parameters']
            seconds = params.get('minutes', 60)
            generation = params.get('generation')
            assert type(seconds) is int
            mode = 'resume' if request['operation'] == 'research.resume' else str(params['mode'])
            value = research_pause.apply(request_id=request['id'], actor=peer.actor, issued=request['created_at'],
                                         now=now, mode=mode, minutes=seconds,
                                         generation=generation if isinstance(generation, str) else None)
            return 'succeeded', value
        except ValueError:
            return 'rejected', {'code': 'research_pause_generation_or_state_changed'}
    if request['operation'].startswith('stop.'):
        from .stop import handle

        return handle(config, peer, request, now, database)
    if request['operation'] in ('analysis.ic', 'diagnostic.collect', 'report.status'):
        from .reports import handle

        return handle(peer, request, now, database)
    raise ProtocolError('Operation has no enabled handler')


def mailbox_tick(config: Config) -> int:
    """Process a bounded batch from the paired replica without starting a service."""
    if not config.enabled or config.role != 'publisher':
        return 0
    try:
        peers = publisher_pairings(config)
        if not peers:
            return 0
        RUNTIME_STATE.require_share(config.shared_root)
    except (OSError, ValueError):
        return 0
    handled = 0
    for peer in peers:
        try:
            handled += _mailbox_peer(config, peer)
        except (OSError, ValueError):
            logger.warning('Remote operations mailbox unavailable')
    return handled


def _mailbox_peer(config: Config, peer: Pairing) -> int:
    shares = _mailbox(config, peer)
    incoming = shares / 'requests'
    receipts = shares / 'receipts'
    handled = 0
    cursor = _root(config) / channel_key(peer) / 'inbox_cursor.json'
    try:
        after = json.loads(cursor.read_text())['after']
    except (OSError, ValueError, KeyError, TypeError):
        after = ''
    if not isinstance(after, str):
        after = ''
    # Rotate the starting position even when every attempted file was invalid.
    last = None
    for file in sorted(incoming.glob('*.json'), key=lambda p: (p.name <= after, p.name)):
        if handled >= 16:
            break
        try:
            request_id = identifier(file.stem)
            receipt_path = receipts / file.name
            if receipt_path.is_file():
                continue
            handled += 1
            last = file.name
            envelope = read_message(file)
            request = verify_request(peer, envelope)
            if request['id'] != request_id:
                raise ProtocolError('Request filename does not match authenticated identity')
            try:
                receipt = accept(config, envelope, route='ticket')
                peer.verify('receipt', receipt)
            except ProtocolError:
                receipt = peer.sign('receipt', Receipt(id=request_id, request_digest=request_digest(request),
                    sequence=1, state='rejected', recorded_at=time(), result={'code': 'request_rejected'}))
            RUNTIME_STATE.publish_bytes(receipt_path, canonical(receipt))
        except (OSError, ValueError, sqlite3.Error):
            logger.warning('Remote operations inbox entry could not be processed')
    if last is not None:
        atomic_json(cursor, {'after': last})
    return handled


class OperationsClient:
    """Persist sent envelopes and import matched signed receipts on demand."""
    def __init__(self, config: Config) -> None:
        if config.role != 'receiver':
            raise ProtocolError('Remote operation client requires the receiver role')
        self.config = config
        self.peer = Pairing.load(config)

    def _local(self, group: str, request_id: str) -> Path:
        return real_tree(_root(self.config) / channel_key(self.peer) / group / (identifier(request_id) + '.json'))

    def _saved(self, request_id: str) -> tuple[Request, dict[str, object]]:
        original = read_message(self._local('outbox', request_id))
        request = verify_request(self.peer, original)
        if request['id'] != request_id:
            raise ProtocolError('Outbox identity mismatch')
        return request, original

    def _receipt(self, request: Request, envelope: dict[str, object]) -> Receipt:
        receipt = verify_receipt(self.peer, envelope, request)
        path = self._local('receipts', request['id'])
        try:
            prior = verify_receipt(self.peer, read_message(path), request)
        except FileNotFoundError:
            pass
        else:
            if prior['sequence'] >= receipt['sequence']:
                return prior
        atomic_json(path, envelope)
        return receipt

    def _delivery(self, request_id: str, channel: Literal['ssh', 'ticket'],
                  status: Literal['pending', 'uncertain', 'denied', 'received', 'expired', 'local'],
                  receipt: Receipt | None = None) -> Delivery:
        delivery: Delivery = {'request_id': request_id, 'host': self.peer.server, 'channel': channel,
                              'status': status, 'receipt': receipt,
                              'retry_channels': self.retry_channels(request_id) if status in ('pending', 'uncertain') else ()}
        if receipt and receipt['result'].get('code') == 'report_status':
            delivery['local_report'] = self.report_from_receipt(receipt)
        if receipt and receipt['result'].get('code') == 'training_status':
            delivery['training_deliveries'] = self.training_deliveries(receipt)
        return delivery

    def local_analysis(self, parameters: dict[str, object]) -> dict[str, object] | None:
        """Try exact already-received inputs before allocating server compute."""
        from .report_content import local_ic_summary

        checked = new_request(self.peer, 'analysis.ic', parameters=parameters)['parameters']
        return local_ic_summary(self.config, self.peer.server, checked)

    def report_from_receipt(self, receipt: Receipt | None) -> dict | None:
        if receipt is None or receipt['result'].get('code') != 'report_status':
            return None
        from .reports import received_report

        return received_report(self.config, self.peer.server, receipt['result'])

    def training_deliveries(self, receipt: Receipt | None) -> list[dict[str, object]]:
        if receipt is None or receipt['result'].get('code') != 'training_status':
            return []
        from .reports import training_deliveries

        return training_deliveries(self.config, self.peer.server, receipt['result'])

    def submit(
        self, operation: str, *, parameters: dict[str, object] | None = None,
        prefer_ssh: bool = True, request_id: str | None = None, try_local: bool = False,
    ) -> Delivery:
        """Reserve a signed request before sending. A repeated submission only checks it."""
        try:
            request = new_request(self.peer, operation, parameters=parameters, request_id=request_id)
        except ProtocolError as exc:
            raise InvalidSubmission(str(exc)) from exc
        identity = request['id']
        envelope = self.peer.sign('request', request)
        try:
            atomic_bytes(self._local('outbox', identity), canonical(envelope), replace=False)
        except FileExistsError:
            saved, _ = self._saved(identity)
            if (saved['operation'] != operation
                    or canonical(saved['parameters']) != canonical(request['parameters'])):
                raise ProtocolError('Request identity already has different content') from None
            return self.query(identity, lookup_remote=True)

        if try_local and operation == 'analysis.ic':
            report = self.local_analysis(request['parameters'])
            if report is not None:
                atomic_json(self._local('local_results', identity), report)
                delivery = self._delivery(identity, 'ticket', 'local')
                delivery['local_report'] = report
                return delivery
        return self.deliver(identity, prefer_ssh=prefer_ssh)

    def _local_result(self, request: Request) -> Delivery | None:
        if request['operation'] != 'analysis.ic':
            return None
        identity = request['id']
        try:
            report = json.loads(self._local('local_results', identity).read_text(encoding='utf-8'))
        except FileNotFoundError:
            return None
        if not isinstance(report, dict):
            raise ProtocolError('Invalid saved local report')
        delivery = self._delivery(identity, 'ticket', 'local')
        delivery['local_report'] = report
        return delivery

    def _cached_receipt(self, request: Request) -> Receipt | None:
        request_id = request['id']
        try:
            return verify_receipt(self.peer, read_message(self._local('receipts', request_id)), request)
        except FileNotFoundError:
            pass
        remote = _mailbox(self.config, self.peer) / 'receipts' / (request_id + '.json')
        try:
            return self._receipt(request, read_message(remote))
        except FileNotFoundError:
            return None

    def query(self, request_id: str, *, lookup_remote: bool = False) -> Delivery:
        """Check the original request and optionally look up its signed server receipt."""
        request, _ = self._saved(request_id)
        if local := self._local_result(request):
            return local
        try:
            route = json.loads(self._local('transport', request_id).read_text())
        except FileNotFoundError:
            route = {}
        channel: Literal['ssh', 'ticket'] = 'ssh' if route.get('channel') == 'ssh' else 'ticket'
        receipt = self._cached_receipt(request)
        if receipt:
            return self._delivery(request_id, channel, 'received', receipt)
        if self._local('denied', request_id).is_file():
            return self._delivery(request_id, channel, 'denied')
        in_window = within_receipt_window(request, time())
        if in_window and not lookup_remote:
            return self._delivery(request_id, channel, 'pending')
        if channel == 'ssh' or route.get('ssh_attempted') or (lookup_remote and route):
            # A lost acknowledgement can leave the only copy in the server ledger.
            # A timeout or an older server cannot prove that the operation expired.
            try:
                if not self.peer.ssh_alias:
                    return self._delivery(request_id, 'ssh', 'uncertain')
                reply = _ssh(self.peer.ssh_alias, self.peer.sign('lookup', request))
                if reply.returncode != 0:
                    return self._delivery(request_id, 'ssh', 'uncertain')
                envelope = load_json(reply.stdout)
                if envelope.get('kind') != 'missing':
                    return self._delivery(request_id, 'ssh', 'received', self._receipt(request, envelope))
                missing = self.peer.verify('missing', envelope)
                if missing != {'id': request_id, 'request_digest': request_digest(request)}:
                    return self._delivery(request_id, 'ssh', 'uncertain')
            except (TimeoutExpired, OSError, ProtocolError):
                return self._delivery(request_id, 'ssh', 'uncertain')
        return self._delivery(request_id, channel, 'pending' if in_window else 'expired')

    def status(self, request_id: str) -> Receipt | None:
        return self.query(request_id)['receipt']

    def retry_channels(self, request_id: str) -> tuple[str, ...]:
        request, _ = self._saved(request_id)
        if (self._local_result(request) is not None or self._local('denied', request_id).is_file()
                or not within_receipt_window(request, time())):
            return ()
        return (('ssh',) if self.peer.ssh_alias else ()) + (
            ('ticket',) if OPERATIONS[request['operation']].backup_channel else ())

    def deliver(self, request_id: str, *, prefer_ssh: bool | None = True,
                require_channel: bool = False) -> Delivery:
        request, envelope = self._saved(request_id)
        if local := self._local_result(request):
            return local
        route = self._local('transport', request_id)
        try:
            original_channel = json.loads(route.read_text())['channel']
        except FileNotFoundError:
            original_channel = None
        if prefer_ssh is None:
            prefer_ssh = original_channel != 'ticket'
        channel: Literal['ssh', 'ticket'] = 'ssh' if prefer_ssh and self.peer.ssh_alias else 'ticket'
        denial = self._local('denied', request_id)
        if denial.is_file():
            return self._delivery(request_id, channel, 'denied')
        try:
            prior = self._cached_receipt(request)
        except OSError:
            if channel != 'ssh':
                raise
            prior = None
        if prior:
            return self._delivery(request_id, channel, 'received', prior)
        if not within_receipt_window(request, time()):
            return self.query(request_id)
        if require_channel and prefer_ssh and channel != 'ssh':
            raise ValueError('SSH is unavailable for this pairing')
        if original_channel is None:
            atomic_json(route, {'channel': channel})
        if channel == 'ssh' and (alias := self.peer.ssh_alias):
            if original_channel == 'ticket':
                atomic_json(route, {'channel': 'ticket', 'ssh_attempted': True})
            try:
                result = _ssh(alias, envelope)
            except FileNotFoundError:
                if require_channel:
                    return self._delivery(request_id, channel, 'uncertain')
                channel = 'ticket'
                if original_channel is None:
                    atomic_json(route, {'channel': channel})
            except (TimeoutExpired, OSError):
                return self._delivery(request_id, channel, 'uncertain')
            else:
                if result.returncode == 2:
                    atomic_json(denial, {'request_digest': request_digest(request), 'recorded_at': time()})
                    return self._delivery(request_id, channel, 'denied')
                if result.returncode != 0:
                    return self._delivery(request_id, channel, 'uncertain')
                try:
                    receipt = self._receipt(request, load_json(result.stdout))
                except (OSError, ProtocolError):
                    return self._delivery(request_id, channel, 'uncertain')
                return self._delivery(request_id, channel, 'received', receipt)
        if not OPERATIONS[request['operation']].backup_channel:
            return self._delivery(request_id, 'ticket', 'denied')
        try:
            RUNTIME_STATE.require_share(self.config.shared_root)
            target = _mailbox(self.config, self.peer) / 'requests' / (request_id + '.json')
            RUNTIME_STATE.publish_bytes(target, canonical(envelope))
        except (OSError, ValueError):
            delivery = self._delivery(request_id, 'ticket', 'uncertain')
            delivery['reason'] = 'syncthing_unavailable'
            return delivery
        return self._delivery(request_id, 'ticket', 'pending')
