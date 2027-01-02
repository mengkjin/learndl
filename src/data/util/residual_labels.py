"""Version the holding window and missing-observation contract shared by labels and model inputs."""
from __future__ import annotations

from enum import StrEnum

__all__ = ['ResidualPolicy', 'ACTIVE_RESIDUAL_POLICY']


class ResidualPolicy(StrEnum):
    LEGACY = 'inclusive_v0'
    HOLDING = 'holding_complete_v1'


# Change only together with the reviewed label history, training blocks and model build.
ACTIVE_RESIDUAL_POLICY = ResidualPolicy.LEGACY
