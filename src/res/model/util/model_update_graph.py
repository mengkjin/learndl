"""Resolve model dependency edges and order automatic update candidates."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from yaml import YAMLError

from src.proj import Logger, PATH
from src.shared.model_provenance import metadata_path, read_properties, validate_build

from .config import ModelConfig
from .core import ModelPath
from .core.model_path import source_models
from .final_source import FinalSource
from .hidden_source import _document, _selector, check_retired, HiddenSourceError
from .lifecycle import ModelLifecycle, _read

__all__ = ['UpdateGraph', 'scan_graph']


@dataclass
class UpdateGraph:
    edges: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    names: dict[str, str] = field(default_factory=dict)
    builds: dict[str, str] = field(default_factory=dict)
    unreadable: set[str] = field(default_factory=set)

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


def scan_graph() -> UpdateGraph:
    from .model_update import automatic_model_eligible

    graph = UpdateGraph()
    registrations = ModelLifecycle.registrations()
    registered = {Path(row['base']).resolve() for row in registrations}
    graph.names.update((row['name'], ModelPath(row['name']).full_name) for row in registrations)
    active = {}
    fingerprints: dict[str, list[str]] = {}
    for model, base, archived in source_models(PATH.model):
        if archived or (base / '.build-preview-only').exists():
            continue
        name = model.full_name
        try:
            identity = read_properties(metadata_path(base, 'property.jsonl')).get('build')
            fingerprint = validate_build(identity)['fingerprint'] if identity is not None else ''
            check_retired(model, phase='graph', build=fingerprint)
        except HiddenSourceError:
            continue
        except (OSError, ValueError, KeyError, TypeError) as exc:
            Logger.warning(f'Model dependency identity unavailable for {name}: {exc}')
            graph.unreadable.add(name)
            fingerprint = ''
        active[name] = model
        graph.builds[name] = fingerprint
        graph.names[name] = name
        if fingerprint:
            fingerprints.setdefault(fingerprint, []).append(name)

    pending = sorted(name for name, model in active.items()
                     if model.base.resolve() in registered or automatic_model_eligible(model))
    visited: set[str] = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        model = active[name]
        graph.edges[name] = edges = {}
        if not model.conf_file('model').is_file():
            continue
        try:
            target = (_read(ModelLifecycle(model.base).target_file)
                      if model.requires_fit and model.base.resolve() in registered else {})
            config = ModelConfig(model, stage=2, resume=1, selection=0, short_test=model.is_short_test,
                                 override=target.get('model'), vb_level='never')
            receipt = _document(model.base, 'hidden_sources.json')
            bindings = receipt.get('inputs', [])
            if receipt and (receipt.get('build') != graph.builds[name]
                            or len(bindings) != len(config.input_hidden_types)):
                raise ValueError('Invalid hidden binding')
            for binding, reference in zip(bindings, config.input_hidden_types):
                if _selector(reference)[0].full_name != _selector(binding['reference'])[0].full_name:
                    raise ValueError('Hidden selector changed after binding')
                expected = validate_build(binding['build'])['fingerprint']
                matches = fingerprints.get(expected, [])
                if len(matches) == 1:
                    edges.setdefault(matches[0], []).append(binding['reference'])
            for expression in config.input_final_types:
                source = FinalSource.parse(expression)
                if source.kind == 'model_pred':
                    upstream, _, _ = _selector(source.reference)
                    if upstream.full_name in active:
                        edges.setdefault(upstream.full_name, []).append(expression)
        except (OSError, ValueError, KeyError, TypeError, AssertionError, YAMLError) as exc:
            Logger.warning(f'Model dependency configuration unavailable for {name}: {exc}')
            graph.unreadable.add(name)
        pending.extend(edges)
    return graph
