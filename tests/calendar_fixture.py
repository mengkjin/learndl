"""Use a stable trading calendar in historical tests without modifying the local market database."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import pandas as pd

from src.proj.cal.basic import BC

__all__ = ['historical_calendar']


@contextmanager
def historical_calendar() -> Iterator[None]:
    """Load the bundled history with the 2026 weekday closures from the local exchange calendar."""
    # BasicCalendar gives database rows priority over its bundled fallback.
    # Pin the holiday dates needed for the 120-session schedule starting in 2017.
    closed = [
        20260101, 20260102, 20260216, 20260217, 20260218, 20260219, 20260220, 20260223,
        20260406, 20260501, 20260504, 20260505, 20260619, 20260925,
        20261001, 20261002, 20261005, 20261006, 20261007,
    ]
    overrides = pd.DataFrame({'calendar': closed, 'trade': 0})
    # Restore all cached arrays and indexes together, even after a failing test.
    with patch.dict(vars(BC), {'_loaded': False}, clear=True):
        with patch.object(pd, 'read_feather', return_value=overrides):
            BC.ensure_data()
        yield
