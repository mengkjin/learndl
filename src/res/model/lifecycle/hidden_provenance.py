"""Content identity and historical input selection for hidden model nodes."""
from __future__ import annotations

from contextlib import ExitStack
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

from portalocker.exceptions import LockException

from src.shared.file_ops import atomic_json
from src.shared.model_manifest import ModelManifest, json_digest
from src.shared.model_provenance import metadata_path, read_properties

from src.res.model.core.model_path import ModelPath
from src.res.model.prediction.final_source import FinalSource
from .model_source import model_source_path
from .hidden_source import HiddenSource, HiddenSourceError, HiddenSourceIssue, hold_hidden_sources, resolve_hidden_sources

__all__ = ['checkpoint', 'configured_sources', 'representation_version', 'node_inputs',
           'record_inputs', 'historical_changes', 'evaluation_inputs', 'lock_inputs', 'copy_inputs']


def checkpoint(model: ModelPath, source: HiddenSource, date: int, *, phase: str, index: int) -> int:
    binding = source.binding
    dates = ModelPath.sub_dirs(source.path.archive(binding['number']), as_int=True)
    eligible = dates[dates <= date]
    if len(eligible):
        return int(eligible[-1])
    build = read_properties(metadata_path(model.base, 'property.jsonl')).get('build', {})
    raise HiddenSourceError(HiddenSourceIssue(
        'checkpoint_coverage', model.full_name, build.get('fingerprint', ''), phase,
        f'{source.path.base} has no eligible checkpoint at or before {date}',
        'Restore the required checkpoint from the fixed build', binding['reference'], index,
        expected=binding['build'], locations=(str(source.path.base),)))


def _config(model: ModelPath):
    from src.res.model.config.config import ModelConfig

    return ModelConfig(model, stage=2, resume=1, selection=0, short_test=model.is_short_test, vb_level='never')


def configured_sources(model: ModelPath, *, phase: str):
    if not model.requires_fit:
        return ()
    return resolve_hidden_sources(model, _config(model).input_hidden_types, phase=phase)


def _final_models(config):
    for expression in config.input_final_types:
        source = FinalSource.parse(expression)
        if source.kind == 'model_pred':
            yield expression, model_source_path(source.reference)


@lru_cache(maxsize=8192)
def _digest(path: Path, stamp: tuple[int, int, int, int]) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _content(path: Path) -> str:
    stat = path.stat()
    return _digest(path.resolve(), (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def lock_inputs(locks: ExitStack, model: ModelPath, sources, *, lineage: tuple[Path, ...] = (),
                visited: set[Path] | None = None) -> bool:
    """Keep the transitive representation stable across loading, fit and provenance writes."""
    base = model.base.resolve()
    if base in lineage:
        raise ValueError('Cyclic hidden dependency: ' + ' → '.join(map(str, (*lineage, base))))
    if visited is None:
        visited = set()
    if base in visited:
        return False
    locks.enter_context(hold_hidden_sources(model, sources, phase='execution'))
    from src.res.model.lifecycle.state import LifecycleState

    final = list(_final_models(_config(model))) if model.conf_file('model').is_file() else []
    for expression, path in final:
        try:
            locks.enter_context(LifecycleState(path.base).lock(existing_only=True))
        except LockException as exc:
            raise HiddenSourceError(HiddenSourceIssue(
                'busy', model.full_name, '', 'execution', f'Source is locked: {path.full_name}',
                'Retry when available', reference=expression, retryable=True)) from exc
        LifecycleState.approved_path(path)
    for path in [*(source.path for source in sources), *(path for _, path in final)]:
        upstream = ModelPath(path.base)
        lock_inputs(locks, upstream, configured_sources(upstream, phase='prediction'),
                    lineage=(*lineage, base), visited=visited)
    visited.add(base)
    return bool(sources or final)


def representation_version(model: ModelPath, date: int, number: int, submodel: str, *,
                           lineage: tuple[Path, ...] = (), start: int | None = None, end: int | None = None) -> str:
    base = model.base.resolve()
    if base in lineage:
        raise ValueError('Cyclic model representation: ' + ' -> '.join(map(str, (*lineage, base))))
    archive = model.archive(number, date, submodel)
    configs = (path for path in model.conf().glob('*.yaml')
               if path.name in {'model.yaml', 'schedule.yaml'} or path.name.startswith('algo.'))
    from src.res.model.config.parameter_input import get_config_dict

    weights = {file.name: _content(file) for file in sorted(archive.glob('*.pt'))}
    saved = {file.name: {key: value for key, value in get_config_dict(file).items()
                         if key not in {'model.name', 'model.end_date'} and not key.startswith('env.verbosity')}
             for file in sorted(configs)}
    upstream = configured_sources(model, phase='representation') if weights else ()
    lineage = (*lineage, base)
    final = []
    if weights and model.conf_file('model').is_file():
        for expression, path in _final_models(_config(model)):
            source = ModelPath(path.base)
            number = int(path.use_model_nums[0])
            submodel = path.use_submodel
            dates = ModelPath.sub_dirs(path.archive(number), as_int=True)
            finish = date if end is None else end
            prior = dates[dates < start] if start is not None else ()
            eligible = dates[(dates >= start) & (dates < finish)] if start is not None else dates[dates < finish]
            selected = [*prior[-1:], *eligible]
            build = read_properties(metadata_path(path.base, 'property.jsonl')).get('build', {})
            final.append((expression, build.get('fingerprint'), [
                (int(day), representation_version(source, int(day), number, submodel, lineage=lineage,
                                                  start=start, end=finish)) for day in selected]))
    return json_digest([weights, saved, node_inputs(model, upstream, date, lineage=lineage, start=start, end=end), final])


def node_inputs(model: ModelPath, sources, date: int, *, lineage: tuple[Path, ...] = (),
                start: int | None = None, end: int | None = None) -> list[dict]:
    inputs = []
    for index, source in enumerate(sources, 1):
        binding = source.binding
        selected = checkpoint(model, source, date, phase='data', index=index)
        number, submodel = binding['number'], binding['submodel']
        inputs.append(dict(reference=binding['reference'], build=source.fingerprint, date=selected,
                           number=number, submodel=submodel, content=representation_version(
                               ModelPath(source.path.base), selected, number, submodel, lineage=lineage, start=start, end=end)))
    return inputs


def evaluation_inputs(config, windows: dict[str, list[int]]) -> dict[int, list[dict]]:
    sources = config.value_dict.get('hidden_sources', ())
    if not sources:
        return {}
    model = config.base_path
    dates = {int(date) for number in config.model_num_list
             for date in ModelPath.sub_dirs(model.archive(number), as_int=True)
             if date <= config.end_date}
    if not windows:
        windows = {str(date): [date, int(config.end_date)] for date in dates}
    return {int(date): node_inputs(model, sources, int(date), start=first, end=last)
            for date, (first, last) in sorted(windows.items())}


def _receipt(model):
    import json

    path = metadata_path(model.base, 'hidden_node_inputs.json')
    try:
        return path, json.loads(path.read_text())
    except FileNotFoundError:
        return path, {}


def record_inputs(model: ModelPath, date: int, number: int, submodels, manifest: ModelManifest, inputs) -> None:
    path, records = _receipt(model)
    for submodel in submodels:
        key = f'{number}:{date}:{submodel}'
        records[key] = {'weights': manifest.nodes[key]['weights'], 'inputs': inputs,
                        'run_id': manifest.nodes[key].get('run_id')}
    atomic_json(path, records)


def copy_inputs(source: ModelPath, destination: ModelPath, manifest: ModelManifest) -> None:
    _, records = _receipt(source)
    selected = {key: record for key, record in records.items()
                if key in manifest.nodes and manifest.nodes[key].get('weights') == record.get('weights')}
    if selected:
        path, _ = _receipt(destination)
        atomic_json(path, selected)


def historical_changes(model: ModelPath, sources) -> tuple[list[dict], list[str], dict[str, str]]:
    """Compare new effective choices only with receipts for these exact weights."""
    manifest = ModelManifest.read(metadata_path(model.base, 'model_manifest.json'))
    _, receipts = _receipt(model)
    changed, unknown, matched = [], [], {}
    for number_dir in model.archive().glob('*'):
        if not number_dir.name.isdecimal():
            continue
        for node in number_dir.glob('*/*'):
            if node.parent.name.isdecimal() and any(node.glob('*.pt')):
                key = f'{number_dir.name}:{node.parent.name}:{node.name}'
                record = receipts.get(key)
                weights = {file.name: _content(file) for file in node.glob('*.pt')
                           if file.name in {'state_dict.pt', 'boost_dict.pt', 'boost_head.pt'}}
                if not record or record['weights'] != weights or key not in manifest.nodes:
                    unknown.append(key)
                    continue
                node_record = manifest.nodes[key]
                observed = node_inputs(model, sources, int(node.parent.name),
                                       start=node_record.get('data_start'), end=node_record.get('data_end'))
                if record['inputs'] != observed:
                    changed.append(dict(node=key, before=record['inputs'], after=observed,
                                        run_id=record.get('run_id')))
                elif record.get('run_id') and record['run_id'] == manifest.nodes[key].get('run_id'):
                    matched[key] = record['run_id']
    return changed, unknown, matched
