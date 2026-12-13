"""Public API for the fixed remote operation registry."""
from __future__ import annotations

from src.automation.artifact_exchange.core import Config
from src.automation.remote_operations.protocol import OPERATIONS, Pairing, ProtocolError, Receipt
from src.automation.remote_operations.service import Delivery, OperationsClient

__all__ = ['RemoteAPI']


class RemoteAPI:
    @classmethod
    def operations(cls) -> tuple[str, ...]:
        """List operation names supported by this checkout."""
        return tuple(OPERATIONS)

    @classmethod
    def paired_host(cls) -> str | None:
        """Return the configured receiver target without disclosing pairing material."""
        try:
            config = Config.load()
            return Pairing.load(config).server if config.role == 'receiver' else None
        except (OSError, ValueError):
            return None

    @classmethod
    def submit(cls, operation: str, *, prefer_ssh: bool = True, expected_host: str | None = None) -> Delivery:
        """Submit one registered request for the currently paired server."""
        client = OperationsClient(Config.load())
        if expected_host is not None and expected_host != client.peer.server:
            raise ProtocolError('Remote target does not match the pairing')
        return client.submit(operation, prefer_ssh=prefer_ssh)

    @classmethod
    def status(cls, request_id: str, *, expected_host: str | None = None) -> Receipt | None:
        """Query a previously sent request; return None until its receipt arrives."""
        client = OperationsClient(Config.load())
        if expected_host is not None and expected_host != client.peer.server:
            raise ProtocolError('Remote target does not match the pairing')
        return client.status(request_id)
