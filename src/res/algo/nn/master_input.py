"""History requirements for the MASTER daily and weekly token grid."""
from __future__ import annotations

__all__ = ['WINDOWS', 'WARMUP', 'history_length']

WINDOWS = (5, 20)
WARMUP = max(WINDOWS)


def history_length(
    tokens: int, weekly_tokens: int, feature_set: str = 'daily', *, persisted: bool = False,
) -> int:
    if not 0 <= weekly_tokens < tokens:
        raise ValueError('MASTER requires at least one daily token')
    warmups = {'daily': WARMUP, 'alpha158': 0 if persisted else 60, 'alpha360': 59}
    if feature_set not in warmups:
        raise ValueError(f'Unknown MASTER feature set: {feature_set}')
    return warmups[feature_set] + tokens + 4 * weekly_tokens
