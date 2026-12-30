"""Discover approved models and existing production files only during explicit reconciliation."""
from __future__ import annotations

from pathlib import Path

from . import production
from .manifest import relative_path
from src.shared.artifact_config import Config

__all__ = ['sync_current', 'sync_current_safe']


def _inventory(root: Path) -> list[Path]:
    from src.proj import PATH
    from src.res.model.core.model_path import ModelPath
    from src.res.model.lifecycle.manager import ModelLifecycle
    from .delivery_log import delivery_log

    paths: list[Path] = []
    for registration in ModelLifecycle.registrations():
        if registration['stage'] != 'production':
            continue
        try:
            model = ModelLifecycle.approved_path(ModelPath(registration['name']), registered=True)
            paths.extend(production.model_files(model.base))
        except (OSError, ValueError) as exc:
            delivery_log(f'production model inventory skipped for {registration["name"]}: {exc}', failed=True)
    for directory in (PATH.pred, PATH.trade_port, PATH.fmp_port, PATH.fmp_acc, PATH.rslt_trade):
        for path in directory.rglob('*'):
            if not path.is_file():
                continue
            try:
                relative_path(path.relative_to(root).as_posix())
            except ValueError:
                continue
            paths.append(path)
    return paths


def sync_current(config: Config | None = None):
    """Retry prepared deliveries before accessing the model registry and output trees."""
    return production.reconcile(_inventory, config)


def sync_current_safe():
    from .delivery_log import delivery_log

    try:
        outcomes = sync_current()
        failed = [item for item in outcomes if item['status'] != 'published']
        published = [item for item in outcomes if item['status'] == 'published']
        if outcomes:
            delivery_log(f'production reconciliation published {len(published)} package(s), '
                         f'{len(failed)} failed ids={production.package_ids(published)}', failed=bool(failed))
        for item in failed:
            delivery_log(f'production reconciliation {item["status"]}: {item.get("error") or item.get("reason")} '
                         f'{item["attempt_receipt"]}', failed=True)
    except Exception as exc:
        delivery_log(f'production reconciliation failed: {exc}', failed=True)
