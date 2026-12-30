"""Durable Watchdog notice queue shared by health checks, producers and the mail worker."""
from __future__ import annotations

import hashlib
import json
import sqlite3

from . import config

__all__ = ['queue', 'publish', 'control_error']


def queue() -> sqlite3.Connection:
    path = config.runtime_dir() / 'watchdog-notices.sqlite'
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.executescript('''
        CREATE TABLE IF NOT EXISTS cuda_probe_events (
            id TEXT PRIMARY KEY, failed INTEGER NOT NULL, detail TEXT NOT NULL,
            observed TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS cuda_manual_notices (
            id TEXT PRIMARY KEY, detail TEXT NOT NULL, observed TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS cuda_events (
            id TEXT PRIMARY KEY, failed INTEGER NOT NULL, detail TEXT NOT NULL,
            observed TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS snapshots (id INTEGER PRIMARY KEY AUTOINCREMENT, data TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS errors (id TEXT PRIMARY KEY, detail TEXT NOT NULL, sent INTEGER NOT NULL DEFAULT 0);
    ''')
    return db


def publish(state, failures, probed):
    with queue() as db:
        db.execute('INSERT INTO snapshots(data) VALUES (?)',
                   (json.dumps({'alerts': state['alerts'], 'failures': failures, 'probed': probed}),))


def control_error(exc):
    detail = f'{type(exc).__name__}: {exc}'
    with queue() as db:
        db.execute('INSERT OR IGNORE INTO errors(id,detail) VALUES (?,?)',
                   (hashlib.sha256(detail.encode()).hexdigest(), detail))
