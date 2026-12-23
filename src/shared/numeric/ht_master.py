"""Column contracts for the six stock inputs and the shared index sequence."""
from __future__ import annotations

from src.shared.numeric.qlib import ALPHA158

__all__ = ['COLUMNS', 'WINDOWS', 'BANDS', 'PERIODS', 'SIDES', 'MISSING', 'FLOW', 'FIN', 'TECH', 'integer_list']

BANDS = ('sm', 'md', 'lg', 'elg')
PERIODS = ('day', 'open', 'close')
SIDES = ('buy', 'sell')
FLOW = (
    *(f'{side}_{s}_mix' for side in SIDES for s in BANDS), 'amount_hhi',
    *(f'{side}_{s}_{unit}_float' for unit in ('vol', 'amount') for s in BANDS
      for side in (*SIDES, 'net')),
    *(f'{side}_{s}_{unit}' for unit in ('vol', 'amount') for s in BANDS
      for side in (*SIDES, 'net')),
    *(f'{kind}_{period}_{unit}{norm}' for kind in ('active', 'large') for period in PERIODS
      for unit in ('vol', 'amount') for norm in ('', '_share', '_float')),
)
FIN = tuple(('BPLF EPTTM CFPTTM DPTTM SG1Y EG1Y CFG1Y OPG1Y ROED1Q '
             'ROETTM ROATTM ROICTTM GPTTM NPTTM SV5Y EV5Y CFV5Y ROEV5Y ATOTTM CFR CD2D '
             'SUE SUR UEPERC CONEPS CONROE CONNP').split())
TECH = (
    'RET5D', 'RET1M', 'RET12M', 'WRET3M', 'STD1M', 'VSTD1M', 'ATR1M', 'IVR1M',
    'TURN1M', 'TSTD1M', 'BTURN1M', *ALPHA158[:9],
    'STD10D', 'VSTD10D', 'TSTD10D',
    *(f'CORR{k}10D' for k in ('C','O','H','L','VWAP','V','T','VC','VO','VH','VL','VVWAP')),
    'L2H', 'VWAP2C',
)
_PV = ('open', 'close', 'high', 'low', 'vwap', 'volume')
COLUMNS = {'hta158': ALPHA158, 'htmf93': FLOW, 'htf64': FIN + TECH,
           'htpv1': _PV, 'htpv5': _PV, 'htpv20': _PV}
# Length and calendar stride. Fundamental dates use prior month ends plus today's close.
WINDOWS = {'hta158': (10, 1), 'htmf93': (10, 1), 'htf64': (12, 1),
           'htpv1': (60, 1), 'htpv5': (40, 5), 'htpv20': (24, 20)}
MISSING = -1.e6  # Reserved for missing standardized observations, including padded tokens.


def integer_list(value: str | int | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """ScriptTool can deliver the same seed or build selection as text, an int or a tuple."""
    if isinstance(value, str):
        return tuple(int(item) for item in value.split(','))
    items = (value,) if isinstance(value, int) else tuple(value)
    if any(type(item) is not int for item in items):
        raise ValueError('Use comma-separated integers')
    return items
