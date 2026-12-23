"""Daily Huatai research signals. Only sibling models participate in reconstruction."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.res.factor.core.classes.alpha_model import Amodel

__all__ = ['BRANCHES', 'GROUPS', 'combine', 'daily_controls']

_PV = ('htm_pv1', 'htm_pv5', 'htm_pv20')
_GRU = tuple(f'htm_{key}_gru' for key in ('a158', 'mf93', 'f64'))
_MASTER = tuple(f'htm_{key}_master' for key in ('a158', 'mf93', 'f64'))
BRANCHES = _PV + _GRU + _MASTER
GROUPS = {'htm_pv_combined': _PV, 'htm_gru_combined': _GRU, 'htm_master_combined': _MASTER,
          'htm_gated_combined': _GRU + _MASTER, 'htm_combined': BRANCHES}


def combine(seeds: Mapping[str, pd.DataFrame], universe: pd.Index) -> pd.DataFrame:
    """One date, secid-indexed frames with one column per independent build."""
    if not universe.is_unique or set(seeds) - set(BRANCHES):
        raise ValueError('Expected unique security ids and HTM branches only')
    means = pd.DataFrame(index=universe, columns=list(BRANCHES), dtype=float)
    support = {}
    for name in BRANCHES:
        values = seeds.get(name, pd.DataFrame())
        if not values.index.is_unique or not values.columns.is_unique:
            raise ValueError(f'Duplicate security or seed for {name}')
        values = values.reindex(universe).replace([np.inf, -np.inf], np.nan)
        support[name + '_seeds'] = values.count(axis=1).astype('uint8')
        if not values.empty:
            means[name] = values.mean(axis=1)
    scores = (means - means.mean()) / means.std(ddof=0).replace(0., 1.)
    result = scores.copy()
    for name, group in GROUPS.items():
        result[name] = scores[list(group)].mean(axis=1)
    result['branches'] = scores.count(axis=1).astype('uint8')
    result['all_nine'] = result.branches.eq(9)
    return pd.concat([result, pd.DataFrame(support, index=universe)], axis=1)


def daily_controls(date: int, scores: pd.DataFrame) -> pd.DataFrame:
    """Project linear combination on exact-date legs. Never substitute an earlier observation."""
    baseline = ['hy_scores_v5', 'df_scores_v3', 'gru_day_V1']
    controls = {}
    for name, extra in [('daily_three', []), ('daily_original', ['vendor']),
                        ('daily_rebuilt', ['htm_combined'])]:
        parts = []
        for key in baseline + extra:
            signal = scores[key].dropna()
            if signal.empty:
                break
            parts.append(Amodel(date, signal.to_numpy(), signal.index.to_numpy(), key).pre_process())
        else:
            joint = Amodel.combine_linear(parts, date=date)
            controls[name] = pd.Series(joint.alpha, index=joint.secid)
            continue
        controls[name] = pd.Series(dtype=float)
    return pd.DataFrame(controls, index=scores.index)
