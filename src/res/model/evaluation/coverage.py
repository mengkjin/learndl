"""Read evaluation receipts and check metric coverage without constructing a trainer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    'EVAL_LABEL_MATURITY', 'STAT_COLS', 'RECEIPT_PATH', 'file_stamp', 'receipt_digest',
    'evaluation_label_state', 'read_state', 'pending_nodes', 'complete_dates',
]

EVAL_LABEL_MATURITY = 11
STAT_COLS = ('rankic_rtn', 'rankic_std', 'top5pct', 'mid20pct', 'bot5pct')
RECEIPT_PATH = Path('snapshot/test_resume.json')


def file_stamp(path: Path) -> list[int]:
    try:
        st = path.stat()
    except FileNotFoundError:
        return []
    return [st.st_size, st.st_mtime_ns]


def receipt_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def evaluation_label_state(dates, *, predict: bool = False) -> tuple[str, int]:
    """Identify available label inputs without loading their values."""
    from src.data.util import DataBlock
    from src.proj import DB

    dump = DataBlock.path_preprocess('y', 'predict' if predict else 'fit')
    files = sorted(p for p in dump.rglob('*') if p.is_file()) if dump.is_dir() else [dump]
    for date in dates:
        files.extend((DB.path('labels', 'ret10_lag', int(date)), DB.path('models', 'tushare_cne5_exp', int(date))))
    stamps = [(str(path), file_stamp(path)) for path in files]
    return receipt_digest(stamps), max((stamp[1] for _, stamp in stamps if stamp), default=0)


def read_state(base: Path) -> dict:
    """Read either a completed receipt or the in-progress marker."""
    try:
        state = json.loads((base / RECEIPT_PATH).read_text())
    except (FileNotFoundError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def pending_nodes(state: dict) -> list[tuple[int, int]]:
    """Read nodes whose weights may have changed without a completed test."""
    if state.get('state') != 'writing':
        return []
    return [(int(date), int(number)) for date, number in state['nodes']]


def complete_dates(frame: pd.DataFrame, members, submodels, columns: tuple[str, ...] = STAT_COLS) -> np.ndarray:
    if not set(columns).issubset(frame.columns):
        return np.array([], dtype=int)
    complete = frame.dropna(subset=list(columns))
    complete = complete[complete.model_num.isin(members) & complete.submodel.isin(submodels)]
    counts = complete.drop_duplicates(['date', 'model_num', 'submodel']).groupby('date').size()
    return counts.index[counts == len(members) * len(submodels)].to_numpy()
