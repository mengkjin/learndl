"""Resolve selected public package exports on their first access."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from typing import Any

__all__ = ['lazy_exports']


def lazy_exports(
    namespace: dict[str, Any],
    exports: Mapping[str, Sequence[str | tuple[str, str]]],
    *,
    modules: Mapping[str, str] | None = None,
) -> tuple[Callable[[str], Any], Callable[[], list[str]], list[str]]:
    """Return module hooks and public names for explicit, grouped re-exports.

    A pair gives the public name followed by the original attribute name.
    The modules mapping exposes module objects directly, such as Base.
    """
    package = namespace['__name__']
    targets: dict[str, tuple[str, str | None]] = {}

    def add(public: str, source: str, attribute: str | None) -> None:
        if public in targets:
            raise ValueError(f'{package} exports {public!r} more than once')
        targets[public] = source, attribute

    for source, entries in exports.items():
        for name in entries:
            public, attribute = (name, name) if isinstance(name, str) else name
            add(public, source, attribute)
    for public, source in (modules or {}).items():
        add(public, source, None)

    def resolve(name: str) -> Any:
        if name not in targets:
            raise AttributeError(f'module {package!r} has no attribute {name!r}')
        source, attribute = targets[name]
        module = import_module(source, package)
        value = module if attribute is None else getattr(module, attribute)
        namespace[name] = value
        return value

    def public_dir() -> list[str]:
        return sorted(namespace.keys() | targets.keys())

    return resolve, public_dir, list(targets)
