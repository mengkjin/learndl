"""Discover local and received model builds and preserve their catalog identities."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from src.shared.artifact_config import Config
from src.ops.artifact_exchange.core import received_batches
from src.ops.artifact_exchange.model_builds import archived_builds, load
from src.shared.file_ops import real_tree
from src.shared.model_provenance import metadata_path, model_id, read_properties

__all__ = ['ModelManagementContext', 'management_context', 'inventory', 'model_views']


@dataclass(frozen=True)
class ModelManagementContext:
    config: Config
    state: Path
    model_root: Path
    model_archive: Path
    instance_lock: Path | None = None
    running_instances: Callable[[], Iterable[Mapping]] | None = None

    @classmethod
    def from_monitor(cls, config: Config, state: Path, instances):
        from src.proj import PATH

        return cls(config, state, PATH.model, PATH.model_archive,
                   instances.state / 'operations.lock' if instances else None,
                   instances.discover if instances else None)


def management_context(
    config: Config, *, state: Path | None = None, instance_state: Path | None = None,
    running_instances: Callable[[], Iterable[Mapping]] | None = None,
) -> ModelManagementContext:
    """Build the local model inventory and dashboard guard for a service or view."""
    from src.proj import PATH

    if state is None:
        root = PATH.local / 'learndl_monitor'
        state = real_tree(root / 'model_preview')
        state.mkdir(parents=True, exist_ok=True, mode=0o700)
        instance_state = root / 'experiments'
        instance_state.mkdir(parents=True, exist_ok=True, mode=0o700)
    if running_instances is None and instance_state is not None:
        from src.ops.experiment_instances import discover_instances
        running_instances = partial(discover_instances, instance_state, PATH.main)
    lock = None if instance_state is None else instance_state / 'operations.lock'
    return ModelManagementContext(config, state, PATH.model, PATH.model_archive, lock, running_instances)


def model_views(state: Path) -> dict:
    path = state / 'model_views.json'
    return json.loads(real_tree(path).read_text()) if path.exists() else {}


def inventory(context, *, details=False):
    from src.proj import MACHINE
    from src.res.model.core.model_path import source_models

    from .ticket_status import TicketStatus

    views = model_views(context.state)
    status = TicketStatus(context.config).status_by_build()
    rows = {}

    def add(host, origin, name, build, path, archived, external, preview_only=False):
        identity = model_id(dict(host=host, model=origin))
        key = sha256(json.dumps([identity, build, str(path)]).encode()).hexdigest()
        rows[key] = dict(id=key, model_id=identity, host=host, source_name=origin, name=name,
                         build=build, path=str(path), archived=archived, external=external,
                         preview_only=preview_only, hidden=views.get(identity, {}).get(build, 'active') != 'active')

    for path, index in archived_builds(context.config):
        relative = path.relative_to(context.config.results / 'external/models')
        add(index['host'], index['model'], relative.parts[-2], path.name, path,
            len(relative.parts) == 4, True)
    for path, manifest in received_batches(context.config, 'model_training'):
        origin = manifest.get('experiment') or manifest['task']
        add(manifest.get('host') or 'unknown', origin, origin, '', path.parent, False, True, True)
    for model, path, stamp in source_models(context.model_root):
        build = stamp
        with suppress(OSError, ValueError, KeyError, TypeError):
            build = read_properties(metadata_path(path, 'property.jsonl')).get('build', {}).get('name') or stamp
        add(context.config.source_host, model.full_name, model.full_name, build, path, bool(stamp),
            False, (path / '.build-preview-only').exists())
    from yaml import safe_load
    from src.res.model.core.basic import parse_model_input
    from src.res.model.core.model_path import ModelPath
    from src.res.model.lifecycle.manager import ModelLifecycle
    registered = ModelLifecycle.production_names()
    for row in rows.values():
        model = ModelPath(row['name'])
        row['short_name'] = model.model_name
        fields = parse_model_input(row['name'])
        row.update(module_type=fields['module_type'], module=fields['module_name'],
                   short='yes' if fields['st'] else 'no', stage='unknown', started='')
        row['host_display'] = row['host'] if row['external'] else MACHINE.name
        base = real_tree(row['path'])
        properties = {}
        with suppress(OSError, ValueError, KeyError, TypeError):
            properties = read_properties(metadata_path(base, 'property.jsonl'))
        saved_build = properties.get('build', {})
        identity = load(base / 'build.json', {}).get('build', {}) if row['external'] else saved_build
        row['fingerprint'] = identity.get('fingerprint')
        if row['external']:
            ticket = status.get((row['host'], row['fingerprint']), {})
            row.update(ticket)
            if row.get('server_name'):
                row['local_name'] = row['name']
                row['name'] = row['server_name']
                row['short_name'] = ModelPath(row['name']).model_name
        row['created_at'] = identity.get('created_at') or saved_build.get('created_at')
        if not row['created_at'] and not row['external'] and not row['preview_only']:
            with suppress(OSError):
                birthtime = getattr(base.stat(), 'st_birthtime', None)
                if birthtime:
                    row['created_at'] = datetime.fromtimestamp(birthtime, timezone.utc).isoformat()
        with suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
            row['started'] = properties.get('initial_training', {}).get('started_at', '')
        with suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
            row['stage'] = safe_load(metadata_path(base, 'lifecycle.yaml').read_text()).get('stage', 'unknown')
        row['stage'] = ModelLifecycle.catalog_stage(row['name'], row['stage'], registered, archived=row['archived'])
        if details:
            from .details import model_details

            row.update(model_details(row, properties))
    return rows
