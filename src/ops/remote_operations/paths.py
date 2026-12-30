"""Resolve private state, shared mailboxes and durable receipts without starting a service."""
from __future__ import annotations

from pathlib import Path

from src.shared.artifact_config import Config
from src.shared.file_ops import real_tree
from .protocol import Pairing, channel_key

__all__ = ['state_root', 'mailbox', 'receipt_database']

_WIRE = 'remote_operations'


def state_root(config: Config) -> Path:
    return real_tree(config.state / _WIRE)


def mailbox(config: Config, peer: Pairing) -> Path:
    return real_tree(config.shared_root / _WIRE / channel_key(peer))


def receipt_database(config: Config) -> Path:
    """Expose the private database location for the backup owner."""
    return real_tree(state_root(config) / 'receipts.sqlite')
