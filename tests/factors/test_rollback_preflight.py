"""No data or artifacts are touched when the aggregate rollback cannot proceed."""
from typing import cast

import numpy as np
import unittest
from unittest.mock import Mock, patch

from src.api.pkgs.factor import FactorAPI
from src.data.download.tushare.basic import TSBackUpDataTransform
from src.workflows import rollback


class RollbackPreflightTest(unittest.TestCase):
    def run_rollback(self, date: int, *, cutoff: int, updated: int, error: str | None = None):
        data = Mock()
        factors = Mock(spec=FactorAPI)
        with (patch.object(rollback.MACHINE, "updatable", True),
              patch.object(rollback.CALENDAR, "update_to", return_value=cutoff),
              patch.object(rollback.CALENDAR, "updated", return_value=updated),
              patch.object(rollback, "refresh_daily") as annual,
              patch.object(rollback.PreProcessorTask, "rollback") as preprocess):
            if error is None:
                rollback.rollback_update(date, data_rollback=data, factors=cast(type[FactorAPI], factors))
            else:
                with self.assertRaisesRegex((ValueError, RuntimeError), error):
                    rollback.rollback_update(date, data_rollback=data, factors=cast(type[FactorAPI], factors))
        self.assertEqual(factors.mock_calls, [])
        data.assert_not_called()
        annual.assert_not_called()
        preprocess.assert_not_called()

    def test_trusted_cutoff_with_no_remaining_sessions_skips_every_writer(self):
        # Saturday cutoff still maps to the preceding Friday.
        self.run_rollback(20261211, cutoff=20261212, updated=20261211)

    def test_pending_range_requires_working_factor_rollback_before_any_write(self):
        self.run_rollback(20261210, cutoff=20261211, updated=20261211, error="No data was changed")

    def test_backup_cleanup_keeps_the_trusted_session(self):
        clear_day = Mock()
        clear_backed = Mock()

        class BackupFixture(TSBackUpDataTransform):
            def get_baked_dates(self):
                return [20261210, 20261211, 20261214]

            def clear_day(self, date):
                clear_day(date)

            def clear_backed(self, date):
                clear_backed(date)

        with patch.object(rollback.CALENDAR, "range", return_value=np.array([20261211, 20261214])):
            BackupFixture.clear(20261211)
        clear_day.assert_called_once_with(20261214)
        clear_backed.assert_called_once_with(20261214)

    def test_invalid_future_and_too_early_dates_are_read_only(self):
        for date, error in ((20261240, "valid YYYYMMDD"), (20261212, "not a trading day"),
                            (20261214, "after the available"), (20261112, "ten-session")):
            with self.subTest(date=date):
                self.run_rollback(date, cutoff=20261211, updated=20261211, error=error)
