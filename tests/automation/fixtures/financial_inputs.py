"""Reconstruct the frozen December 26 inputs for historical replay tests only."""
from __future__ import annotations

__all__ = ['december_26_inputs']


def december_26_inputs(current: dict[str, str]) -> dict[str, str]:
    """Undo only the known later supplements, leaving other mutations detectable."""
    inputs = current.copy()
    huaye = 'income/n_income_attr_p/600240/20250331/20250430'
    inputs.pop(huaye)
    inputs.pop(huaye + '/exclude')
    for issuer, period, day in ((600927, 20241231, 20251207), (600927, 20250930, 20251207),
                                (603093, 20241231, 20251024)):
        for field in ('oth_assets', 'adv_receipts', 'contract_liab'):
            inputs.pop(f'balance/{field}/{issuer}/{period}/{day}')
    prefix = 'balance/inventories/600927/20250930/'
    inputs[prefix + '20251206'] = inputs.pop(prefix + '20251207')
    return inputs
