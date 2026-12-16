"""Public API for the fixed remote operation registry."""
from __future__ import annotations

from src.ops.artifact_exchange.core import Config
from src.ops.remote_operations.managed import ManagedOperation, managed_operations, model_tickets
from src.ops.remote_operations.protocol import Pairing, ProtocolError, Receipt
from src.ops.remote_operations.service import Delivery, OperationsClient

__all__ = ['RemoteAPI']


class RemoteAPI:
    @classmethod
    def operations(cls) -> tuple[str, ...]:
        """List operation names supported by this checkout."""
        return tuple(row['operation'] for row in managed_operations())

    @classmethod
    def catalog(cls) -> tuple[ManagedOperation, ...]:
        """Describe transport and authorization for each operation."""
        return managed_operations()

    @classmethod
    def model_ticket_overview(cls, config: Config | None = None) -> dict[str, object]:
        """Read the existing model outbox while keeping approval in Model Management."""
        store = model_tickets(config)
        return {'tickets': store.list(), 'ticket_host': store.paired_server()}

    @classmethod
    def paired_host(cls) -> str | None:
        """Return the configured receiver target without disclosing pairing material."""
        try:
            config = Config.load()
            return Pairing.load(config).server if config.role == 'receiver' else None
        except (OSError, ValueError):
            return None

    @classmethod
    def submit(cls, operation: str, *, parameters: dict[str, object] | None = None,
               prefer_ssh: bool = True, expected_host: str | None = None,
               request_id: str | None = None, try_local: bool = False) -> Delivery:
        """Submit one registered request for the currently paired server."""
        client = OperationsClient(Config.load())
        if expected_host is not None and expected_host != client.peer.server:
            raise ProtocolError('Remote target does not match the pairing')
        return client.submit(
            operation, parameters=parameters, prefer_ssh=prefer_ssh, request_id=request_id, try_local=try_local,
        )

    @classmethod
    def local_analysis(cls, parameters: dict[str, object], *, expected_host: str) -> dict[str, object] | None:
        client = OperationsClient(Config.load())
        if expected_host != client.peer.server:
            raise ProtocolError('Remote target does not match the pairing')
        return client.local_analysis(parameters)

    @classmethod
    def result(cls, request_id: str, *, expected_host: str, lookup_remote: bool = False) -> dict[str, object]:
        client = OperationsClient(Config.load())
        if expected_host != client.peer.server:
            raise ProtocolError('Remote target does not match the pairing')
        try:
            result = client.query(request_id, lookup_remote=lookup_remote)
        except FileNotFoundError:
            if not lookup_remote:
                raise
            return {'request_id': request_id, 'status': 'uncertain', 'receipt': None, 'retry_channels': (),
                    'reason': 'original_request_not_found'}
        return {'request_id': result['request_id'], 'status': result['status'], 'receipt': result['receipt'],
                'reason': result.get('reason'), 'retry_channels': result['retry_channels'],
                'local_report': result.get('local_report'),
                'training_deliveries': result.get('training_deliveries', [])}

    @classmethod
    def resend(cls, request_id: str, *, expected_host: str, prefer_ssh: bool | None = None) -> Delivery:
        """Retry the original envelope only, retaining explicit server denials."""
        client = OperationsClient(Config.load())
        if expected_host != client.peer.server:
            raise ProtocolError('Remote target does not match the pairing')
        return client.deliver(request_id, prefer_ssh=prefer_ssh, require_channel=prefer_ssh is not None)

    @classmethod
    def status(cls, request_id: str, *, expected_host: str | None = None) -> Receipt | None:
        """Query a previously sent request; return None until its receipt arrives."""
        client = OperationsClient(Config.load())
        if expected_host is not None and expected_host != client.peer.server:
            raise ProtocolError('Remote target does not match the pairing')
        return client.status(request_id)
