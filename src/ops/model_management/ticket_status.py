"""Read signed server status and local ticket summaries without running ticket operations."""
from __future__ import annotations

from hashlib import sha256
import hmac
import json
import re

from src.shared.artifact_config import Config
from src.shared.artifact_sandbox import sandboxed
from src.ops.artifact_exchange.model_builds import load
from src.shared.file_ops import real_tree

__all__ = ['TicketPeer', 'TicketStatus', 'ID']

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


class TicketStatus:
    """Read-only ticket catalog used by inventory and the ticket service."""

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
