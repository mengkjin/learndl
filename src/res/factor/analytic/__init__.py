"""Factor analysis registry assembled from the supported tests."""
from __future__ import annotations

from src.proj.bases import TestType
from .test_basics import BaseFactorAnalyticTest
from .factor_perf import FactorPerfTest
from .fmp_optim import OptimFMPTest
from .fmp_top import TopFMPTest
from .fmp_t50 import T50FMPTest
from .fmp_screen import ScreenFMPTest
from .fmp_revscreen import RevScreenFMPTest
from .fmp_reinforce import ReinforceFMPTest

__all__ = [
    'BaseFactorAnalyticTest', 'FactorPerfTest', 'OptimFMPTest', 'TopFMPTest', 'T50FMPTest',
    'ScreenFMPTest', 'RevScreenFMPTest', 'ReinforceFMPTest', 'get_test_class',
]

_TESTS = {
    cls.TEST_TYPE: cls for cls in (
        FactorPerfTest, OptimFMPTest, TopFMPTest, T50FMPTest,
        ScreenFMPTest, RevScreenFMPTest, ReinforceFMPTest,
    )
}


def get_test_class(test_type: TestType):
    if test_type not in _TESTS:
        raise ValueError(f'Invalid test type: {test_type}')
    return _TESTS[test_type]
