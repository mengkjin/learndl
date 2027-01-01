"""Read only the source reports needed by the requested templates."""
from __future__ import annotations

__all__ = [
    'ModelInput',
    'resolve_spec',
    'read_sheet',
    'load_inputs',
    'common_dates',
]

from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

from openpyxl.utils.exceptions import InvalidFileException

import numpy as np
import pandas as pd

from src.shared.numeric.return_version import report_return_version
from src.shared.model_report import ReportReader, resolve_report

from .statistics import recover_returns
from .types import CompareConfig, CompareModelSpec


@dataclass
class ModelInput:
    name: str
    excel: Path
    inference_dir: Path | None
    hidden_model_num: int
    ic: pd.Series | None = None
    top: pd.DataFrame | None = None
    return_version: str | None = None


def resolve_spec(value, *, require_excel=True) -> ModelInput:
    spec = value if isinstance(value, CompareModelSpec) else CompareModelSpec(value)
    source = getattr(spec.model, 'base', spec.model)
    path = Path(source)
    directory = None
    if path.suffix.lower() in ('.tar', '.xlsx'):
        excel = path
    else:
        if not path.is_dir():
            from src.res.model.core.model_path import ModelPath
            path = ModelPath(spec.model).base
        directory = path.resolve()
        excel = resolve_report(directory / 'results')
    if spec.excel_path is not None:
        excel = Path(spec.excel_path)
    if spec.inference_dir is not None:
        directory = Path(spec.inference_dir).resolve()
    if require_excel and not excel.is_file():
        raise FileNotFoundError(excel)
    if spec.hidden_model_num < 0:
        raise ValueError('hidden_model_num must be nonnegative')
    return ModelInput(spec.name or (directory.name if directory else excel.stem.removeprefix('detailed_alpha_data_').split('_at_')[0]),
                      excel.resolve(), directory, spec.hidden_model_num)


def read_sheet(book: pd.ExcelFile | ReportReader, sheet: str, selectors: dict, date_col: str, metrics: list[str]):
    if sheet not in book.sheet_names:
        raise ValueError(f'Missing {sheet}; available: {book.sheet_names}')
    df = book.table(sheet) if isinstance(book, ReportReader) else pd.read_excel(book, sheet_name=sheet)
    required = set(selectors) | {date_col} | set(metrics)
    if missing := required - set(df.columns):
        raise ValueError(f'{sheet}: missing columns {sorted(missing)}')
    # Only identity/index columns can contain merged-cell continuations.
    identity = [c for c in ('prefix', 'factor_name', 'benchmark', 'strategy', 'suffix', 'topN') if c in df]
    df[identity] = df[identity].ffill()
    available = df[list(selectors)].drop_duplicates().to_dict('records')
    for column, value in selectors.items():
        df = df.loc[df[column] == value]
    if df.empty:
        raise ValueError(f'{sheet}: no match for {selectors}; available: {available}')
    dates = pd.to_datetime(df[date_col].astype(str), format='%Y%m%d', errors='raise')
    df = df.assign(**{date_col: dates.dt.strftime('%Y%m%d').astype(int)})
    if df.duplicated(date_col).any():
        raise ValueError(f'{sheet}: duplicate business key/date after selection {selectors}')
    df = df.set_index(date_col).sort_index()[metrics].apply(pd.to_numeric, errors='raise')
    return df.replace([np.inf, -np.inf], np.nan)


def load_inputs(models, config: CompareConfig, *, diagnostics: list[dict] | None = None):
    inputs = [resolve_spec(model, require_excel=diagnostics is None) for model in models]
    if len(inputs) < 2:
        raise ValueError('Select at least two models')
    if len({m.name for m in inputs}) != len(inputs):
        raise ValueError('Model display names must be unique; set CompareModelSpec.name')
    if len({m.excel for m in inputs}) != len(inputs):
        raise ValueError('Select distinct model reports')
    needs_ic = bool(set(config.templates) & {'ic', 'complementarity'})
    needs_top = bool(set(config.templates) & {'top', 'complementarity'})
    for model in inputs:
        try:
            with ReportReader(model.excel) as book:
                for kind, needed in (('ic', needs_ic), ('top', needs_top)):
                    if not needed:
                        continue
                    try:
                        if kind == 'ic':
                            model.return_version = report_return_version(book)
                            model.ic = read_sheet(book, 'factor@ic_curve',
                                                  {'factor_name': config.submodel, 'benchmark': config.ic_benchmark},
                                                  'date', ['ic']).ic
                            if diagnostics is not None:
                                model.ic = model.ic.dropna()
                        else:
                            curve = read_sheet(book, config.top_sheet,
                                               {'factor_name': config.submodel, 'benchmark': config.top_benchmark,
                                                'strategy': config.top_strategy, 'suffix': config.top_suffix,
                                                'topN': config.top_n}, 'trade_date', ['pf', 'bm', 'excess'])
                            calendar = config.trade_dates
                            if calendar is None:
                                from src.proj import CALENDAR
                                calendar = CALENDAR.range(int(curve.index.min()), int(curve.index.max()),
                                                          'td', until_today=False)
                            model.top = recover_returns(curve, calendar)
                    except (OSError, ValueError, KeyError) as exc:
                        if diagnostics is None:
                            raise
                        diagnostics.append({'template': kind, 'model': model.name, 'reason': str(exc)})
        except (OSError, ValueError, BadZipFile, InvalidFileException) as exc:
            if diagnostics is None:
                raise
            diagnostics.append({'template': 'report', 'model': model.name, 'reason': str(exc)})
    versions = {model.return_version for model in inputs if model.ic is not None}
    if len(versions) > 1:
        raise ValueError('Cannot compare IC across different return_version values or mix tagged and legacy reports')
    return inputs


def common_dates(series, config: CompareConfig) -> pd.Index:
    dates = series[0].index
    for item in series[1:]:
        dates = dates.intersection(item.index)
    dates = dates.sort_values()
    if config.start is not None:
        dates = dates[dates >= config.start]
    if config.end is not None:
        dates = dates[dates <= config.end]
    if dates.empty:
        raise ValueError('No common dates within the requested window')
    return dates
