"""Register CNE5 in the intermediate-data pipeline while retaining its domain calculator."""
from __future__ import annotations

from src.data.update.basic import BasicCustomUpdater
from src.data.update.schedule import UpdateStage
from src.proj import Base
from src.res.risk.api import RiskModelUpdater

__all__ = ['CNE5Updater']


class CNE5Updater(BasicCustomUpdater):
    """Publish exposures, regression outputs, covariance and specific risk as one job."""

    UPDATE_STAGE = UpdateStage.RISK
    DEPENDS_ON = ('STUpdater',)
    SELECTION_KEY = RiskModelUpdater.SELECTION_KEY
    ACCEPTABLE_UPDATE_TYPES = (Base.UpdateType.UPDATE, Base.UpdateType.ROLLBACK, Base.UpdateType.RECALC)

    @classmethod
    def parse_update_input(cls, update_type: Base.UpdateType, **kwargs) -> dict[str, bool]:
        # The calculator owns the two different exposure and risk windows.
        return {'overwrite': update_type == Base.UpdateType.RECALC}

    @classmethod
    def proceed_update(
        cls, start: int | None = None, end: int | None = None, overwrite: bool = False,
        rollback_date: int | None = None, **kwargs,
    ) -> Base.UpdateFlag:
        from src.res.risk import TuShareCNE5_Calculator

        if rollback_date is not None:
            return TuShareCNE5_Calculator.rollback(rollback_date)
        if overwrite:
            if start is None or end is None:
                raise ValueError('CNE5 recalculation requires both start and end')
            return TuShareCNE5_Calculator.recalculate(start, end)
        return TuShareCNE5_Calculator.update()
