"""A read-only attribute evaluated on class or instance access."""
from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

__all__ = ['class_property']

T = TypeVar('T')


class class_property(Generic[T]):
    """Expose a computed value through the class as well as its instances."""

    def __init__(self, getter: Callable[[], T]):
        self._getter = getter

    def __get__(self, instance: object, owner: type | None = None) -> T:
        return self._getter()
