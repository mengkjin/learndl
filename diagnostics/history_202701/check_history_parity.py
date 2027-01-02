"""Controls for same-input historical cross-engine comparison."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd

from diagnostics.history_202701.history_parity import audit_pair, compare_tables

__all__ = []


class ParityTest(TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({'secid': [1, 2, 3], 'value': [0., np.nan, -1.], 'listed': [True, True, False]})

    def test_compare(self):
        a = self.frame
        self.assertTrue(compare_tables(a, a.iloc[::-1], ['secid'])['passed'])
        for b in (a.fillna(0), a.assign(value=a.value + 1), a.astype({'value':'float32'}), a.assign(listed=False)):
            self.assertFalse(compare_tables(a, b, ['secid'])['passed'])

    def test_reject_bad_keys_and_infinity(self):
        for b in (self.frame.assign(secid=1), self.frame.assign(value=np.inf), self.frame.iloc[1:]):
            with self.assertRaises((ValueError, AssertionError)):
                compare_tables(self.frame, b, ['secid'])

    def test_different_input_versions(self):
        with TemporaryDirectory() as folder:
            a, b = Path(folder) / 'a', Path(folder) / 'b'
            a.write_bytes(b'v1')
            b.write_bytes(b'v2')
            with self.assertRaisesRegex(ValueError, 'input manifests'):
                audit_pair(a, b, a, b, ['secid'], 0, 0)
