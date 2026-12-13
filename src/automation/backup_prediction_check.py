"""Compare isolated prediction results with a recorded one-day reference."""
from __future__ import annotations

import argparse
from datetime import datetime
from math import isfinite
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.automation.console import logger
from src.shared.file_ops import atomic_json, real_tree

__all__ = ['compare_predictions', 'main']


def _predictions(source: Path, date: int, column: str) -> pd.Series:
    required = ['date', 'secid', column]
    if source.suffix == '.parquet':
        frame = pd.read_parquet(source, columns=required)
    elif source.suffix == '.csv':
        frame = pd.read_csv(source, usecols=required, dtype={'secid': 'string'})
    else:
        raise ValueError('Use a CSV or Parquet file with date, secid and one numeric prediction column')
    dates = pd.to_numeric(frame['date'], errors='raise')
    frame = frame.loc[dates == date, ['secid', column]].copy()
    keys = frame['secid'].astype('string')
    if frame.empty or keys.isna().any() or (keys.str.len() == 0).any() or keys.duplicated().any():
        raise ValueError('Prediction day must have one nonempty key per security')
    values = pd.to_numeric(frame[column], errors='raise').to_numpy(dtype='float64', na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError('Prediction columns may not contain infinite values')
    return pd.Series(values, index=pd.Index(keys), dtype='float64').sort_index()


def compare_predictions(reference: Path, recovered: Path, *, date: int, column: str,
                        absolute: float, relative: float) -> dict[str, object]:
    """Compare keys and missing positions before checking recorded numerical tolerances."""
    if len(str(date)) != 8:
        raise ValueError('Review date must use YYYYMMDD')
    datetime.strptime(str(date), '%Y%m%d')
    if column in ('date', 'secid') or not all(isfinite(t) and t >= 0 for t in (absolute, relative)):
        raise ValueError('Choose a prediction column and nonnegative finite tolerances')
    old = _predictions(reference, date, column)
    new = _predictions(recovered, date, column)
    absent = old.index.difference(new.index)
    extra = new.index.difference(old.index)
    shared = old.index.intersection(new.index)
    expected = old.loc[shared].to_numpy(dtype='float64')
    actual = new.loc[shared].to_numpy(dtype='float64')
    both_present = np.isfinite(expected) & np.isfinite(actual)
    missing_difference = np.isnan(expected) != np.isnan(actual)
    with np.errstate(over='ignore', invalid='ignore'):
        differences = np.abs(actual[both_present] - expected[both_present])
        changed = ~np.isclose(actual[both_present], expected[both_present], rtol=relative, atol=absolute)
    finite_differences = bool(differences.size and np.isfinite(differences).all())
    return {'date': date, 'reference_rows': len(old), 'recovered_rows': len(new), 'missing_keys': len(absent),
            'extra_keys': len(extra), 'different_missing_positions': int(missing_difference.sum()),
            'numeric_mismatches': int(changed.sum()), 'compared_values': int(both_present.sum()),
            'max_absolute_difference': float(differences.max()) if finite_differences else None,
            'absolute_tolerance': absolute, 'relative_tolerance': relative,
            'passed': bool(not len(absent) and not len(extra) and not missing_difference.any()
                           and not changed.any() and finite_differences)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--recovered', required=True, type=Path)
    parser.add_argument('--date', required=True, type=int)
    parser.add_argument('--column', default='value')
    parser.add_argument('--absolute', required=True, type=float)
    parser.add_argument('--relative', required=True, type=float)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report_path = real_tree(args.report)
        if report_path.exists():
            raise ValueError('Choose a new prediction comparison report')
        report = compare_predictions(real_tree(args.reference), real_tree(args.recovered), date=args.date,
                                     column=args.column, absolute=args.absolute, relative=args.relative)
        atomic_json(report_path, report)
    except (OSError, ValueError) as exc:
        logger.error('Prediction review could not run: %s', exc)
        return 2
    logger.info('Prediction comparison report: %s', report_path)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
