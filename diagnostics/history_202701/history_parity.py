"""Compare one flat master output with a candidate on identical frozen inputs, without publishing."""
from __future__ import annotations

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from src.proj import Logger
from src.proj.db import Load

__all__ = ['compare_tables', 'audit_pair']


def compare_tables(reference: pd.DataFrame, candidate: pd.DataFrame, keys: list[str],
                   atol: float = 1e-10, rtol: float = 1e-10) -> dict:
    """Require exact keys, masks, order of features, and discrete data. Ignore physical row order."""
    if not keys or len(set(keys)) != len(keys) or not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
        raise ValueError('Invalid keys or tolerance')
    for frame in (reference, candidate):
        if frame.empty or not frame.columns.is_unique or frame[keys].isna().any().any():
            raise ValueError('Empty table, duplicate columns or missing key')
        if frame.duplicated(keys).any():
            raise ValueError('Duplicate business key')
    a, b = (f.set_index(keys).sort_index() for f in (reference, candidate))
    pd.testing.assert_index_equal(a.index, b.index, exact=True)
    pd.testing.assert_index_equal(a.columns, b.columns, exact=True)
    if not len(a.columns):
        raise ValueError('No data columns')
    fields = {}
    passed = True
    for col in a:
        x, y = a[col], b[col]
        common = x.notna() & y.notna()
        masks = int((x.isna() != y.isna()).sum())
        stats: dict[str, object] = dict(dtype=str(x.dtype), candidate_dtype=str(y.dtype), nulls=int(x.isna().sum()),
                     null_rate=float(x.isna().mean()), mask_changes=masks)
        if pd.api.types.is_float_dtype(x.dtype) and pd.api.types.is_float_dtype(y.dtype):
            left, right = x[common].to_numpy(dtype=float), y[common].to_numpy(dtype=float)
            if not np.isfinite(left).all() or not np.isfinite(right).all():
                raise ValueError(f'Infinite value in {col}')
            error = np.abs(left - right)
            mismatch = ~np.isclose(right, left, atol=atol, rtol=rtol)
            stats.update(max_abs=float(error.max(initial=0)), changed=int(mismatch.sum()),
                         quantiles=np.quantile(left, [0, .01, .5, .99, 1]).tolist() if len(left) else [])
            if mismatch.any():
                stats['example'] = str(x[common].index[int(np.flatnonzero(mismatch)[0])])
        else:
            stats['changed'] = int((x[common] != y[common]).sum())
        passed &= x.dtype == y.dtype and not masks and not stats['changed']
        fields[col] = stats
    return dict(rows=len(a), keys=keys, atol=atol, rtol=rtol, fields=fields, passed=bool(passed))


def _hash(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def audit_pair(reference: Path, candidate: Path, inputs: Path, other_inputs: Path,
               keys: list[str], atol: float, rtol: float) -> dict:
    """Input manifests must describe sources and parameters, separately from engine identities."""
    identity = _hash(inputs)
    if not inputs.stat().st_size or identity != _hash(other_inputs):
        raise ValueError('Different input manifests')
    files = [reference, candidate]
    signatures = list(map(_hash, files))
    a, b = (Load.pandas(p, missing_ok=False, key_column=None) for p in files)
    result = compare_tables(a, b, keys, atol, rtol)
    if signatures != list(map(_hash, files)) or not identity == _hash(inputs) == _hash(other_inputs):
        raise ValueError('File changed during comparison')
    return dict(inputs=identity, reference=signatures[0], candidate=signatures[1], **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'candidate', 'inputs', 'other_inputs'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--keys', nargs='+', required=True)
    parser.add_argument('--atol', type=float, default=1e-10)
    parser.add_argument('--rtol', type=float, default=1e-10)
    result = audit_pair(**vars(parser.parse_args()))
    Logger.stdout(json.dumps(result, ensure_ascii=False, allow_nan=False))
    raise SystemExit(0 if result['passed'] else 1)
