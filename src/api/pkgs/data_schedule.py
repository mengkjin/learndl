"""Insert the optional sellside download between registered intermediate-data stages."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.data.update.custom.basic import BasicCustomUpdater
from src.data.update.schedule import UpdateStage
from src.data.update.updater import CustomDataUpdater, SellsideDataUpdater
from src.proj import Base

__all__ = ['UpdateBatch', 'update_plan']


@dataclass(frozen=True)
class UpdateBatch:
    """One stage of the validated Custom plan or the sellside download."""

    stage: UpdateStage
    names: tuple[str, ...]

    @property
    def handler(self) -> type[CustomDataUpdater] | type[SellsideDataUpdater]:
        return SellsideDataUpdater if self.stage == UpdateStage.SELLSIDE else CustomDataUpdater

    @property
    def message(self) -> str:
        if self.stage == UpdateStage.SELLSIDE:
            return 'download sellside data'
        if self.stage == UpdateStage.RISK:
            return 'update risk models'
        if self.stage == UpdateStage.AFTER_RISK:
            return 'update affiliated data'
        return f'update affiliated data ({self.stage.name.lower()})'

    def selected(self, keys: Sequence[str]) -> list[str]:
        """Keep index leaf keys intact and never implicitly select a prerequisite."""
        if self.stage == UpdateStage.SELLSIDE:
            return [key for key in keys if key.startswith(SellsideDataUpdater.SELECTION_PREFIX + '.')]
        return [key for key in keys if CustomDataUpdater.selection_name(key) in self.names]

    def check(self, result: Base.UpdateFlagList | Base.UpdateFlag | None) -> None:
        """Stop the daily pipeline before a failed intermediate output reaches consumers."""
        if self.stage == UpdateStage.SELLSIDE:
            return
        status = result.summarize() if isinstance(result, Base.UpdateFlagList) else result
        if status == Base.UpdateFlag.FAILED:
            raise RuntimeError(f'Failed prerequisite: {self.message} {self.names}')


def update_plan() -> tuple[UpdateBatch, ...]:
    """Use the Custom registry as the only source of calculation order."""
    groups: dict[UpdateStage, list[str]] = {UpdateStage.SELLSIDE: [SellsideDataUpdater.__name__]}
    for updater in BasicCustomUpdater.iter_updaters():
        groups.setdefault(updater.UPDATE_STAGE, []).append(updater.__name__)
    return tuple(UpdateBatch(stage, tuple(groups[stage])) for stage in sorted(groups))
