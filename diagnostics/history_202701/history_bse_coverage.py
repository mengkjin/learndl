"""Export read-only BSE factor grid checks without entering a replay or calculating factors."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.ops.maintenance_jobs.financial_bse_dependents import iter_grids
from src.proj import CALENDAR, Logger, PATH

__all__ = ['audit']


def audit() -> Path:
    through = int(CALENDAR.updated())
    rows = pd.DataFrame(list(iter_grids(through, lambda **_: None)))
    if rows.empty or rows.duplicated(['factor', 'date']).any():
        raise ValueError('Invalid BSE audit grid')
    folder = PATH.rslt_custom / 'history_governance/bse_grids' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True, exist_ok=False)
    rows.assign(through=through).to_csv(folder / 'factor_dates.csv', index=False)
    summary = rows.groupby(['factor', 'status'], as_index=False).agg(
        first=('date', 'min'), last=('date', 'max'), partitions=('date', 'size'))
    summary.to_csv(folder / 'coverage.csv', index=False)
    Logger.stdout(f'BSE grid through {through}: {rows.status.value_counts().to_dict()} {folder}')
    return folder


if __name__ == '__main__':
    audit()
