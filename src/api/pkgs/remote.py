"""Public API for the fixed remote operation registry."""
from __future__ import annotations

from src.automation.artifact_exchange.core import Config
from src.automation.remote_operations.protocol import OPERATIONS, Receipt
from src.automation.remote_operations.service import Delivery, OperationsClient

__all__ = ['RemoteAPI']


class RemoteAPI:
    @classmethod
    def operations(cls) -> tuple[str, ...]:
        """List operation names supported by this checkout."""
        return tuple(OPERATIONS)

    @classmethod
    def submit(cls, operation: str, *, prefer_ssh: bool = True) -> Delivery:
        """Submit one registered request for the currently paired server."""
        return OperationsClient(Config.load()).submit(operation, prefer_ssh=prefer_ssh)

    @classmethod
    def status(cls, request_id: str) -> Receipt | None:
        """Query a previously sent request; return None until its receipt arrives."""
        return OperationsClient(Config.load()).status(request_id)
