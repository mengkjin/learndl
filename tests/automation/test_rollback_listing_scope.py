"""Exercise listing date scope before source replacement."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.automation.scheduling.rollback_control import RollbackWindow
from src.workflows.rollback_sources import _SourceFile, _Table


class ListingScopeTest(unittest.TestCase):
    def test_outside_window_changes_fail_before_source_write(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        window = RollbackWindow(20261211, 20261214, 20261216, 20261116)
        target = root / 'existing.feather'
        frozen = root / 'frozen.feather'
        current = pd.DataFrame({'secid': [1, 2], 'list_dt': [20260105, 20261214],
                                'delist_dt': [99991231, 99991231]})
        current.to_feather(target)
        for dates in ([20260106, 20261214], [20261215, 20261214], [20260105, 20261215]):
            corrected = current.assign(list_dt=dates)
            corrected.to_feather(frozen)
            item = _SourceFile('information/description', None, frozen, sha256(frozen.read_bytes()).hexdigest(),
                               target, _Table('info'))
            if dates[0] != 20260105:
                with self.assertRaisesRegex(ValueError, 'outside the rollback window'):
                    item.replacement(window)
            else:
                pd.testing.assert_frame_equal(item.replacement(window), corrected)
        pd.testing.assert_frame_equal(pd.read_feather(target), current)
