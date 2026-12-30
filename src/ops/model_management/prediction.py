"""Explicitly normalize one local prediction column without publishing a new forecast."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.proj import DB
from src.proj.db.io.dataframe import dfIOHandler
from src.proj.db.io.output_lock import output_lock
from src.proj.db.io.snapshot import snapshot_active

if TYPE_CHECKING:
    from src.res.model.core.model_path import PredictorPath

__all__ = ['repair_prediction_column']


def repair_prediction_column(model: PredictorPath, date: int) -> bool:
    """Repair only an existing exact partition, with no business mapper or date fallback."""
    if snapshot_active():
        raise RuntimeError('Prediction repair cannot run inside a read snapshot')
    path = DB.path('pred', model.pred_name, date)
    if not path.is_file():
        raise FileNotFoundError(path)
    with output_lock(path):
        if path.is_symlink():
            raise ValueError(f'Cannot repair a linked prediction file: {path}')
        frame = dfIOHandler.load_polars(path, missing_ok=False)
        column = model.prediction_column(frame.columns)
        if column == model.pred_name:
            return False
        if frame.is_empty() or 'secid' not in frame.columns or column in ('secid', 'date'):
            raise ValueError(f'Invalid prediction table: {path}')
        if 'date' in frame.columns and not (frame['date'] == date).fill_null(False).all():
            raise ValueError(f'Prediction partition date mismatch: {path}')
        return DB.save(frame.rename({column: model.pred_name}), 'pred', model.pred_name, date,
                       overwrite=True, reason='explicit prediction column repair')
