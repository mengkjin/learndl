"""Bind research jobs to admission, safe checkpoint boundaries and result publication."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path

__all__ = ['TrainingServices', 'ManagedResearchServices']


class TrainingServices:
    """Production publication and GPU requirements shared with managed model training."""

    def require_training_cuda(self) -> None:
        from .scheduling.cuda_health import require_training_cuda
        require_training_cuda()

    def batch_outputs(self):
        from .artifact_exchange.production import batch_outputs
        return batch_outputs()

    def saved(self, path: Path, result: bool | Future[bool] = True) -> None:
        from .artifact_exchange.production import saved
        saved(path, result)


class ManagedResearchServices(TrainingServices):
    """Resolve services at the point of use in either an independent or scheduled run."""

    def check_rl_priority(self, save: Callable[[], None] | None = None) -> None:
        from .scheduling.training_scheduler import current, pause_request, request_kind
        from src.shared.training_pause import RLPause

        active = current()
        if not active or request_kind(active) != 'rl':
            return
        if reason := pause_request():
            if save is not None:
                save()
            raise RLPause(reason)

        from .scheduling import research_pause

        if save is None or not (reason := research_pause.checkpoint_request()):
            return
        if not research_pause.mark_saving(reason):
            return
        try:
            save()
        except Exception:
            research_pause.mark_saving(reason, 'save_failed')
            return
        if research_pause.commit_checkpoint(reason, lambda: None):
            raise RLPause(reason)

    def read_rl_config(self, path: Path) -> dict:
        from .scheduling.rl_experiment import read_config
        return read_config(path)

    def rl_bundle(self, metadata: Path, verify: Callable[[Path], tuple[str, list[Path]]]):
        from .artifact_exchange.rl import RLBundleDelivery
        return RLBundleDelivery(metadata, verify)

    def register_study(self, path: Path, experiment: str, run: str) -> None:
        from .artifact_exchange import ArtifactSpec
        from .artifact_exchange.research import register
        study = ArtifactSpec(path, kind='optuna', category='model_training', name=experiment, experiment=experiment)
        register(study, 'optuna', run)
