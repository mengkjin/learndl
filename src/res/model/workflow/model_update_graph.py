"""Resolve model dependency edges and order automatic update candidates."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from yaml import YAMLError

from src.proj import Logger, PATH
from src.shared.file_ops import real_tree
from src.shared.model_provenance import metadata_path, read_properties, validate_build

from src.res.model.config.config import ModelConfig
from src.res.model.core.model_path import ModelPath
from src.res.model.lifecycle.final_source import FinalSource
from src.res.model.lifecycle.hidden_source import _document, _selector, check_retired, HiddenSourceError
from src.res.model.lifecycle.manager import ModelLifecycle
from src.res.model.core.build_state import read_state

__all__ = ['UpdateGraph', 'scan_graph', 'collect_dependencies', 'resolve_dependencies', 'dependency_roots']


@dataclass
class UpdateGraph:
    edges: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
    builds: dict[str, str] = field(default_factory=dict)
    unreadable: set[str] = field(default_factory=set)
    revision: str = ''

    def cycle(self) -> list[str]:
        try:
            tuple(TopologicalSorter(self.edges).static_order())
        except CycleError as exc:
            return list(exc.args[1])
        return []

    def upstream(self, name: str) -> set[str]:
        pending = list(self.edges.get(name, {}))
        seen = set(pending)
        while pending:
            for upstream in self.edges.get(pending.pop(), {}):
                if upstream not in seen:
                    seen.add(upstream)
                    pending.append(upstream)
        return seen

    def order(self, names: Iterable[str]) -> list[str]:
        priority = {name: index for index, name in enumerate(names)}
        sorter = TopologicalSorter({name: self.upstream(name) & priority.keys() for name in priority})
        sorter.prepare()
        ordered: list[str] = []
        ready: set[str] = set()
        while sorter.is_active():
            ready.update(sorter.get_ready())
            name = min(ready, key=lambda value: (bool(self.edges.get(value)), priority[value]))
            ready.remove(name)
            ordered.append(name)
            sorter.done(name)
        return ordered

    def waiting_for(self, name: str, pending: set[str]) -> set[str]:
        return self.upstream(name) & (pending | self.unreadable)


def _references(model: ModelPath, build: str, registered: bool, *, include_unbound: bool = False) -> Iterator[list[str]]:
    if not model.conf_file('model').is_file():
        return
    target = read_state(ModelLifecycle(model.base).target_file) if model.requires_fit and registered else {}
    config = ModelConfig(model, stage=2, resume=1, selection=0, short_test=model.is_short_test,
                         override=target.get('model'), vb_level='never')
    receipt = _document(model.base, 'hidden_sources.json')
    bindings = receipt.get('inputs', [])
    if receipt and (receipt.get('build') != build or len(bindings) != len(config.input_hidden_types)):
        raise ValueError('Invalid hidden binding')
    if include_unbound and not receipt:
        for reference in config.input_hidden_types:
            yield ['name', _selector(reference)[0].full_name, reference]
    for binding, reference in zip(bindings, config.input_hidden_types):
        if _selector(reference)[0].full_name != _selector(binding['reference'])[0].full_name:
            raise ValueError('Hidden selector changed after binding')
        expected = validate_build(binding['build'])['fingerprint']
        yield ['build', expected, binding['reference']]
    for expression in config.input_final_types:
        source = FinalSource.parse(expression)
        if source.kind == 'model_pred':
            upstream, _, _ = _selector(source.reference)
            yield ['name', upstream.full_name, expression]


def dependency_roots() -> tuple[Path, ...]:
    groups = (PATH.model_nn, PATH.model_boost, PATH.model_linear, PATH.model_st, PATH.model_factor)
    return tuple(group for group in groups if group.is_relative_to(PATH.model))


def _directories() -> set[str]:
    paths = set()
    for root in dependency_roots():
        try:
            paths.update(str(base.relative_to(PATH.model)) for base in root.iterdir()
                         if not base.name.startswith('.') and base.is_dir())
        except FileNotFoundError:
            continue
    return paths


def collect_dependencies(previous: dict | None = None, *, changed: Iterable[str] = (),
                         discover: bool = False, all_models: bool = False) -> dict:
    """Read structural inputs. Reuse unchanged model records on incremental refreshes."""
    from .model_update import automatic_model_policy, update_paused

    registrations = ModelLifecycle.registrations()
    registered = {Path(row['base']).resolve() for row in registrations}
    aliases = {row['name']: ModelPath(row['name']).full_name for row in registrations}
    dirty = set(changed)
    entries = dict(previous or {})
    if previous is None or discover:
        paths = _directories()
        dirty.update(paths - entries.keys())
        dirty.update(entries.keys() - paths)
    for relative in sorted(dirty):
        entries.pop(relative, None)
        base = PATH.model / relative
        if (base.parent not in dependency_roots() or base.name.startswith('.') or not base.is_dir()
                or (base / '.build-preview-only').exists()):
            continue
        try:
            model = ModelPath(real_tree(base))
        except (AssertionError, ValueError):
            continue
        name = model.full_name
        if not name:
            continue
        build, unreadable, paused = '', False, False
        try:
            identity = read_properties(metadata_path(base, 'property.jsonl')).get('build')
            build = validate_build(identity)['fingerprint'] if identity is not None else ''
            check_retired(model, phase='graph', build=build)
            paused = update_paused(base, build)
        except HiddenSourceError:
            continue
        except (OSError, ValueError, KeyError, TypeError) as exc:
            Logger.warning(f'Model dependency identity unavailable for {name}: {exc}')
            unreadable = True
        is_registered = base.resolve() in registered
        entries[relative] = dict(name=name, build=build, references=None, registered=is_registered,
                                 root=all_models or is_registered or (not paused and automatic_model_policy(model)),
                                 unreadable=unreadable, paused=paused)

    by_name, by_build = _indexes(entries)
    todo = sorted(relative for relative, row in entries.items() if row['root'])
    seen = set()
    while todo:
        relative = todo.pop()
        if relative in seen:
            continue
        seen.add(relative)
        row = entries[relative]
        if row['references'] is None:
            row['references'] = []
            try:
                row['references'].extend(_references(ModelPath(PATH.model / relative), row['build'], row['registered'],
                                                     include_unbound=all_models))
            except (OSError, ValueError, KeyError, TypeError, AssertionError, YAMLError) as exc:
                Logger.warning(f'Model dependency configuration unavailable for {row["name"]}: {exc}')
                row['unreadable'] = True
        for kind, selector, _ in row['references']:
            todo.extend(_matching(kind, selector, by_name, by_build))
    return dict(entries=entries, aliases=aliases)


def _indexes(entries: dict) -> tuple[dict[str, str], dict[str, list[str]]]:
    by_name = {}
    by_build: dict[str, list[str]] = {}
    for key, row in entries.items():
        by_name[row['name']] = key
        if row['build']:
            by_build.setdefault(row['build'], []).append(key)
    return by_name, by_build


def _matching(kind: str, selector: str, by_name: dict[str, str], by_build: dict[str, list[str]]) -> list[str]:
    if kind == 'name':
        return [by_name[selector]] if selector in by_name else []
    matches = by_build.get(selector, [])
    return matches if len(matches) == 1 else []


def resolve_dependencies(records: dict, *, revision: str = '') -> UpdateGraph:
    """Resolve saved references against the current inventory and walk automatic roots."""
    entries = {row['name']: row for row in records['entries'].values()}
    graph = UpdateGraph(names=records['aliases'] | {name: name for name in entries},
                        builds={name: row['build'] for name, row in entries.items()},
                        unreadable={name for name, row in entries.items() if row['unreadable']},
                        revision=revision)
    by_name, by_build = _indexes(entries)
    pending = sorted(name for name, row in entries.items() if row['root'])
    while pending:
        name = pending.pop()
        if name in graph.edges:
            continue
        graph.edges[name] = edges = {}
        for kind, selector, expression in entries[name]['references'] or ():
            for upstream in _matching(kind, selector, by_name, by_build):
                edges.setdefault(upstream, []).append(expression)
        pending.extend(edges)
    return graph


def scan_graph() -> UpdateGraph:
    return resolve_dependencies(collect_dependencies())
