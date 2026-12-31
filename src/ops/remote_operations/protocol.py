"""Authenticated envelopes for the fixed remote operations registry."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from hmac import compare_digest, digest as authenticate
import json
from pathlib import Path
import re
from stat import S_IMODE, S_ISREG
from time import time
from typing import Literal, TypedDict, cast
from uuid import uuid4

from src.shared.artifact_config import Config
from src.shared.artifact_sandbox import sandboxed
from src.shared.file_ops import real_tree

__all__ = ['LIMIT', 'ProtocolError', 'Operation', 'OPERATIONS', 'Pairing', 'Request', 'Receipt',
           'canonical', 'load_json', 'read_message', 'request_digest', 'new_request', 'verify_request',
           'verify_receipt', 'channel_key', 'identifier', 'request_actor', 'publisher_pairings', 'within_receipt_window']

LIMIT = 8192
_MAX_EPOCH = 10**12
_SKEW = 10
_ID = re.compile(r'[0-9a-f]{32}')
_IDENTITY = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}')
_HEX = re.compile(r'[0-9a-f]{64}')


class ProtocolError(ValueError):
    """A request failed an explicit authentication or operation check."""


@dataclass(frozen=True)
class Operation:
    ttl_seconds: int
    roles: frozenset[str]
    backup_channel: bool = True


OPERATIONS: Mapping[str, Operation] = {
    'host.inspect': Operation(300, frozenset({'codex', 'administrator'})),
    'training.catalog': Operation(300, frozenset({'codex', 'administrator'})),
    'training.submit': Operation(86400, frozenset({'codex', 'administrator'})),
    'training.status': Operation(300, frozenset({'codex', 'administrator'})),
    'research.status': Operation(300, frozenset({'codex', 'administrator'})),
    'research.pause': Operation(300, frozenset({'codex', 'administrator'})),
    'research.resume': Operation(300, frozenset({'codex', 'administrator'})),
    'stop.preview': Operation(120, frozenset({'codex', 'administrator'}), backup_channel=False),
    'stop.status': Operation(300, frozenset({'codex', 'administrator'})),
    'analysis.ic': Operation(900, frozenset({'codex', 'administrator'})),
    'diagnostic.collect': Operation(900, frozenset({'codex', 'administrator'})),
    'report.status': Operation(300, frozenset({'codex', 'administrator'})),
}


class Request(TypedDict):
    id: str
    actor: str
    server: str
    generation: str
    operation: str
    created_at: float
    expires_at: float
    parameters: dict[str, object]


class Receipt(TypedDict):
    id: str
    request_digest: str
    sequence: int
    state: Literal['succeeded', 'unavailable', 'rejected']
    recorded_at: float
    result: dict[str, object]


def canonical(value: object) -> bytes:
    try:
        return json.dumps(value, allow_nan=False, ensure_ascii=True, separators=(',', ':'), sort_keys=True).encode('ascii')
    except (TypeError, ValueError, RecursionError):
        raise ProtocolError('Invalid message encoding') from None


def _object(data: object) -> dict[str, object]:
    if isinstance(data, dict) and all(isinstance(key, str) for key in data):
        return data
    raise ProtocolError('Expected a JSON object')


def load_json(raw: bytes) -> dict[str, object]:
    if len(raw) > LIMIT:
        raise ProtocolError('Message exceeds size limit')
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):
        raise ProtocolError('Invalid message encoding') from None
    return _object(parsed)


def read_message(path: Path) -> dict[str, object]:
    path = real_tree(path)
    if not S_ISREG(path.stat(follow_symlinks=False).st_mode):
        raise ProtocolError('Invalid message file')
    with path.open('rb') as stream:
        return load_json(stream.read(LIMIT + 1))


def identifier(value: object) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ProtocolError('Invalid request identity')
    return value


def _name(value: object) -> str:
    if not isinstance(value, str) or _IDENTITY.fullmatch(value) is None:
        raise ProtocolError('Invalid paired identity')
    return value


def _time(value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 < value < _MAX_EPOCH:
        raise ProtocolError('Invalid protocol timestamp')
    return float(value)


@dataclass(frozen=True)
class Pairing:
    """Credentials for one actor and one server, separate from model tickets."""
    client: str
    server: str
    actor: str
    generation: str
    role: str
    key: bytes = field(repr=False)
    ssh_alias: str | None = None

    @classmethod
    def load(cls, config: Config, *, actor: str | None = None) -> Pairing:
        if not config.enabled or sandboxed():
            raise ProtocolError('Remote operations disabled')
        path = real_tree(config.state / 'remote_operations_peer.json')
        if config.role == 'publisher' and actor is not None:
            actor = _name(actor)
            specific = real_tree(config.state / 'remote_operations_peers' / (actor + '.json'))
            if specific.exists():
                path = specific
        if S_IMODE(path.stat().st_mode) & 0o077:
            raise ProtocolError('Remote operations pairing must be private')
        obj = read_message(path)
        key = obj.get('key')
        role = obj.get('role')
        if not isinstance(key, str) or _HEX.fullmatch(key) is None or role not in ('codex', 'administrator'):
            raise ProtocolError('Invalid remote operations pairing')
        assert isinstance(role, str)
        client = _name(obj.get('client'))
        server = _name(obj.get('server'))
        if client == server or config.source_host != (client if config.role == 'receiver' else server):
            raise ProtocolError('Pairing does not match this machine')
        ssh = obj.get('ssh_alias')
        paired_actor = _name(obj.get('actor'))
        if actor is not None and actor != paired_actor:
            raise ProtocolError('Pairing actor does not match the request')
        return cls(client, server, paired_actor, identifier(obj.get('generation')),
                   role, bytes.fromhex(key), _name(ssh) if ssh is not None else None)

    def _body(self, kind: str, payload: object) -> dict[str, object]:
        return {'protocol': 'learndl.remote_operations', 'version': 1, 'kind': kind,
                'client': self.client, 'server': self.server, 'generation': self.generation, 'payload': payload}

    def sign(self, kind: str, payload: object) -> dict[str, object]:
        body = self._body(kind, payload)
        tag = authenticate(self.key, canonical(body), 'sha256').hex()
        return body | {'tag': tag}

    def verify(self, kind: str, envelope: Mapping[str, object]) -> dict[str, object]:
        if len(canonical(dict(envelope))) > LIMIT:
            raise ProtocolError('Message exceeds size limit')
        payload = _object(envelope.get('payload'))
        expected = self.sign(kind, payload)
        tag = envelope.get('tag')
        expected_tag = expected['tag']
        if (not isinstance(tag, str) or not isinstance(expected_tag, str) or _HEX.fullmatch(tag) is None
                or not compare_digest(expected_tag, tag)):
            raise ProtocolError('Remote operation signature rejected')
        if canonical(expected) != canonical(dict(envelope)):
            raise ProtocolError('Remote operation envelope does not match pairing')
        return payload


def request_actor(envelope: Mapping[str, object]) -> str:
    """Read the untrusted actor for key lookup; authorization still requires verification."""
    return _name(_object(envelope.get('payload')).get('actor'))


def publisher_pairings(config: Config) -> tuple[Pairing, ...]:
    """Read installed pairings, keeping a single active key per actor."""
    if not config.enabled or config.role != 'publisher' or sandboxed():
        return ()
    peers: dict[str, Pairing] = {}
    try:
        legacy = Pairing.load(config)
    except (OSError, ValueError):
        pass
    else:
        peers[legacy.actor] = legacy
    directory = real_tree(config.state / 'remote_operations_peers')
    for path in sorted(directory.glob('*.json'))[:16]:
        try:
            peers[path.stem] = Pairing.load(config, actor=path.stem)
        except (OSError, ValueError):
            # A newer actor entry is authoritative even if it cannot be opened.
            peers.pop(path.stem, None)
    return tuple(peers.values())


def channel_key(peer: Pairing) -> str:
    return sha256(canonical([peer.client, peer.server, peer.actor, peer.generation])).hexdigest()


def request_digest(request: Request) -> str:
    return sha256(canonical(request)).hexdigest()


def _reference(value: object) -> str:
    if (not isinstance(value, str) or len(value) > 180 or
            not re.fullmatch(r'(?:current|shared|linear)/(?:[A-Za-z0-9_][A-Za-z0-9_.@-]*/)*[A-Za-z0-9_][A-Za-z0-9_.@-]*', value)
            or value.endswith('.yaml')):
        raise ProtocolError('Invalid deployed schedule reference')
    return value


def _build(value: object) -> dict[str, object]:
    fields = _object(value)
    model, build = fields.get('model'), fields.get('build')
    if (set(fields) != {'model', 'build', 'fingerprint'} or not isinstance(model, str)
            or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]{0,95}', model)
            or not isinstance(build, str) or not re.fullmatch(r'build[0-9]{8}\.[0-9]{6}\.[0-9]+', build)):
        raise ProtocolError('Invalid model build reference')
    identifier(fields['fingerprint'])
    return fields


def _date_bound(value: object) -> int:
    if type(value) is not int or not 19000101 <= value <= 99991231:
        raise ProtocolError('Invalid date bound')
    try:
        date(value // 10000, value // 100 % 100, value % 100)
    except ValueError as exc:
        raise ProtocolError('Invalid date bound') from exc
    return value


def _parameters(operation: str, value: object) -> dict[str, object]:
    fields = _object(value)
    if operation == 'training.catalog' and set(fields) <= {'after'}:
        return {'after': _reference(fields['after'])} if fields else {}
    if operation == 'training.submit' and set(fields) == {'plan', 'fingerprint'}:
        fingerprint = fields['fingerprint']
        if isinstance(fingerprint, str) and _HEX.fullmatch(fingerprint):
            return {'plan': _reference(fields['plan']), 'fingerprint': fingerprint}
    if operation == 'training.status' and set(fields) == {'request_id'}:
        return {'request_id': identifier(fields['request_id'])}
    if operation == 'research.pause' and set(fields) <= {'mode', 'minutes', 'generation'}:
        mode, minutes = fields.get('mode'), fields.get('minutes', 60)
        if mode in ('new', 'yield') and type(minutes) is int and 1 <= minutes <= 240:
            if 'generation' in fields:
                identifier(fields['generation'])
            return fields
    if operation == 'research.resume' and set(fields) == {'generation'}:
        return {'generation': identifier(fields['generation'])}
    if operation == 'analysis.ic' and {'left', 'right'} <= set(fields) <= {'left', 'right', 'start', 'end'}:
        left, right = _build(fields['left']), _build(fields['right'])
        if left['fingerprint'] == right['fingerprint']:
            raise ProtocolError('Choose two distinct builds')
        bounds = {key: _date_bound(fields[key]) for key in ('start', 'end') if key in fields}
        if bounds.get('start', 0) > bounds.get('end', 99991231):
            raise ProtocolError('Invalid IC comparison dates')
        return {'left': left, 'right': right, **bounds}
    if operation == 'report.status' and set(fields) == {'request_id'}:
        return {'request_id': identifier(fields['request_id'])}
    if operation in ('stop.preview', 'diagnostic.collect') and set(fields) == {'run_id'}:
        return {'run_id': identifier(fields['run_id'])}
    if operation == 'stop.status' and set(fields) == {'preview_id'}:
        return {'preview_id': identifier(fields['preview_id'])}
    if operation in ('host.inspect', 'research.status') and not fields:
        return {}
    raise ProtocolError('Operation parameters rejected')


def new_request(peer: Pairing, operation: str, *, parameters: dict[str, object] | None = None,
                now: float | None = None, request_id: str | None = None) -> Request:
    rule = OPERATIONS.get(operation)
    if rule is None or peer.role not in rule.roles:
        raise ProtocolError('Operation unavailable for this actor')
    created = _time(time() if now is None else now)
    return {'id': uuid4().hex if request_id is None else identifier(request_id),
            'actor': peer.actor, 'server': peer.server,
            'generation': peer.generation, 'operation': operation, 'created_at': created,
            'expires_at': created + rule.ttl_seconds, 'parameters': _parameters(operation, parameters or {})}


def verify_request(peer: Pairing, envelope: Mapping[str, object], *,
                   kind: Literal['request', 'lookup'] = 'request') -> Request:
    payload = peer.verify(kind, envelope)
    operation = payload.get('operation')
    rule = OPERATIONS.get(operation) if isinstance(operation, str) else None
    if rule is None or peer.role not in rule.roles or not isinstance(operation, str):
        raise ProtocolError('Operation unavailable for this actor')
    if (payload.get('actor') != peer.actor or payload.get('server') != peer.server
            or payload.get('generation') != peer.generation):
        raise ProtocolError('Operation parameters or target rejected')
    created_at = _time(payload.get('created_at'))
    expires_at = _time(payload.get('expires_at'))
    if not 0 < expires_at - created_at <= rule.ttl_seconds:
        raise ProtocolError('Request lifetime exceeds the operation limit')
    request: Request = {'id': identifier(payload.get('id')), 'actor': peer.actor, 'server': peer.server,
                        'generation': peer.generation, 'operation': operation,
                        'parameters': _parameters(operation, payload.get('parameters')),
                        'created_at': created_at, 'expires_at': expires_at}
    # Canonical comparison accepts the supported numeric timestamp representation only.
    if canonical(request) != canonical(payload):
        raise ProtocolError('Request has invalid fields')
    return request


def verify_receipt(peer: Pairing, envelope: Mapping[str, object], request: Request) -> Receipt:
    payload = peer.verify('receipt', envelope)
    state, sequence = payload.get('state'), payload.get('sequence')
    digest = request_digest(request)
    if (payload.get('id') != request['id'] or payload.get('request_digest') != digest
            or type(sequence) is not int or sequence < 1):
        raise ProtocolError('Receipt does not match the original request')
    if state not in ('succeeded', 'unavailable', 'rejected'):
        raise ProtocolError('Invalid receipt state')
    assert isinstance(state, str)
    result = _object(payload.get('result'))
    if set(payload) != {'id', 'request_digest', 'sequence', 'state', 'recorded_at', 'result'}:
        raise ProtocolError('Invalid receipt fields')
    return {'id': request['id'], 'request_digest': digest, 'sequence': sequence,
            'state': cast(Literal['succeeded', 'unavailable', 'rejected'], state),
            'recorded_at': _time(payload.get('recorded_at')), 'result': result}


def within_receipt_window(request: Request, now: float) -> bool:
    return request['created_at'] <= now + _SKEW and now <= request['expires_at']
