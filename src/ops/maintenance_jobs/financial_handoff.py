"""Read sealed legacy publications and unfinished work for financial history replay."""
from __future__ import annotations

import json
import sqlite3
from typing import TypedDict

from src.data.util import DataBlock
from src.ops.maintenance_stages import stat_receipt_dates
from src.proj import Base

__all__ = ['ReplayHandoff', 'HandoffScope', 'publication_order']


class HandoffScope(TypedDict):
    bounds: list[int]
    revisions: dict[str, str]
    pending_stats: dict[str, dict[str, list[int]]]
    pending_blocks: dict[str, list[int]]


def publication_order(db: sqlite3.Connection, stage: str) -> dict[str, int]:
    """Read the last publication position for each item within one ledger."""
    return dict(db.execute(
        'SELECT item, max(rowid) FROM checkpoints WHERE stage=? OR stage GLOB ? GROUP BY item',
        (stage, f'*/{stage}'),
    ))


class ReplayHandoff:
    """Use prior outputs as the live baseline and carry forward downstream work."""

    def __init__(self, db: sqlite3.Connection, bounds: tuple[int, int]):
        rows = db.execute("""
            SELECT value FROM checkpoints AS plan
            WHERE plan.stage LIKE '%/scope' AND plan.item='handoff'
              AND EXISTS (SELECT 1 FROM checkpoints AS seal
                          WHERE seal.stage=replace(plan.stage, '/scope', '/complete')
                            AND seal.item='handoff' AND seal.value='true')
            ORDER BY plan.rowid DESC
            """)
        plans: list[HandoffScope] = [json.loads(row[0]) for row in rows]
        plan = next((plan for plan in plans if tuple(plan['bounds']) == bounds), None)
        if plan is None:
            plan = next((plan for plan in plans if plan['bounds'][0] <= bounds[0] <= bounds[1] <= plan['bounds'][1]), None)
        if plan is None:
            raise ValueError(f'Original financial replay handoff is not sealed for {bounds}')
        self.db = db
        self.plan = plan

    def _read(self, phase: str, stage: str, item: str):
        row = self.db.execute(
            'SELECT value FROM checkpoints WHERE stage=? AND item=?',
            (f'{self.plan["revisions"][phase]}/{stage}', item),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def exposure_scope(self) -> tuple[set[int], set[int]]:
        """Read verified regression and exposure dates from the donor stage."""
        return (set(self._read('exposure', 'scope', 'regression') or []),
                set(self._read('exposure', 'scope', 'style') or []))

    def label_checked(self, item: str) -> bool:
        return self._read('labels', 'labels', item) is True

    def stat_dates(self, name: str, period: str) -> set[int]:
        revision = self.plan['revisions']['statistics']
        return stat_receipt_dates(self.db, [(f'{revision}/stats', f'{revision}/stats-plan', name)], name, period)

    def block_plan(self) -> dict[str, list[int]]:
        """Return the frozen targets, including publications interrupted before their receipt."""
        return self._read('datablocks', 'scope', 'blocks') or {}

    def published_block(self, frame: Base.lit.DataBlockTimeFrame, key: str) -> set[int]:
        """Reuse dates only while the legacy publication is still the live block."""
        revision = self.plan['revisions']['datablocks']
        item = f'{frame}/{key}'
        plan = self.block_plan()
        if not plan.get(item):
            return set()
        stage = f'{revision}_block'
        receipt = self._read('datablocks', stage, f'{item}/publish_ready')
        if not receipt or not self._read('datablocks', stage, item):
            return set()
        with DataBlock.preprocess_lock(key, frame):
            path = DataBlock.path_preprocess(key, frame)
            if not path.is_dir() or path.stat().st_ino != receipt.get('inode'):
                return set()
            return set(plan[item]).intersection(map(int, DataBlock.preprocess_dates(key, frame)))
