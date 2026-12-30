"""Bind model writes and lifecycle decisions to process-local scheduling and delivery state."""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future
import json
from pathlib import Path

__all__ = ['ManagedModelServices', 'ManagedExperiments']


class ManagedModelServices:
    """Stateless. Resolve each service inside the caller's current operation."""

    def dependency_change(self, *bases: Path):
        from .scheduling.model_dependency_changes import dependency_change
        return dependency_change(*bases)

    def remote_worklist_active(self) -> bool:
        from .scheduling.training_maintenance import remote_worklist_active
        return remote_worklist_active()

    def allows_empty_fit_resume(self) -> bool:
        from .scheduling.training_maintenance import allows_empty_fit_resume
        return allows_empty_fit_resume()

    def require_training_cuda(self) -> None:
        from .scheduling.cuda_health import require_training_cuda
        require_training_cuda()

    def final_model_delivery(self):
        from .artifact_exchange.research import final_model_delivery
        return final_model_delivery()

    def publish_approved_model(self, base: Path) -> None:
        from .artifact_exchange.production import publish_approved_model_safe
        publish_approved_model_safe(base)

    def batch_outputs(self):
        from .artifact_exchange.production import batch_outputs
        return batch_outputs()

    def saved(self, path: Path, result: bool | Future[bool] = True) -> None:
        from .artifact_exchange.production import saved
        saved(path, result)


class ManagedExperiments:
    """Resolve installed scripts and translate report intents into concrete artifact specs."""

    def schedule_script(self) -> Path:
        from .scheduling.config import resolve_entrypoint
        return resolve_entrypoint('schedule_model')

    def verification_script(self, root: Path) -> Path:
        from .scheduling.config import resolve_entrypoint
        return resolve_entrypoint('factor_sequence_verify', root)

    def verification_pattern(self):
        from .scheduling.config import entrypoint_pattern
        return entrypoint_pattern('factor_sequence_verify')

    def publish_suite(self, folder: Path, status: str) -> None:
        from .artifact_exchange.research import publish_analysis
        publish_analysis(folder, 'factor_sequence', status)

    def publish_comparison(self, output: Path, run_id: str, mode: str) -> None:
        from .artifact_exchange import ArtifactSpec
        from .artifact_exchange.research import publish_safe
        spec = ArtifactSpec(output.resolve(), category='factor_sequence', experiment=f'v5/{mode}')
        publish_safe('factorseq_v5_compare', run_id, [spec], status='success')

    def register_comparison(self, directory: Path, members: tuple[str, ...]) -> None:
        from .artifact_exchange import ArtifactSpec
        from .artifact_exchange.research import register
        spec = ArtifactSpec(directory, category='model_compare', experiment=directory.name, members=members)
        register(spec, 'model_compare', str(directory))

    def inspect_delivery(self, roots: Mapping[str, Path]):
        from src.ops.artifact_exchange.core import Config

        c = Config.load()
        records = []
        names = {Path(p).name for p in roots.values()}
        for directory in (c.state / "outbox", c.state / "received", c.results):
            if not directory.exists():
                continue
            pattern = "source.json" if directory == c.results else "*.json"
            for p in directory.rglob(pattern):
                try:
                    text = p.read_text()
                    if any(n in text for n in names):
                        records.append(dict(path=str(p), record=json.loads(text)))
                except (OSError, ValueError):
                    continue
        return dict(
            enabled=c.enabled,
            role=c.role,
            shared=str(c.shared_root),
            state=str(c.state),
            records=records,
            shared_packets=[
                str(p)
                for p in (c.shared_root / "artifact_exchange").rglob("*.transfer.zip")
                if any(n in str(p) for n in names)
            ],
            note="Only published records prove local publication. Receiver receipts are local to the receiver; absence here does not prove delivery failure.",
        )
