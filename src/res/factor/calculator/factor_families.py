"""Declare factor families that execute together for a single target date."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import cache, cached_property
from hashlib import sha256
import json
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .factor_calc import FactorCalculator

__all__ = ['FactorFamily', 'register_factor_family', 'validate_factor_families', 'factor_family', 'group_factor_families']

_T = TypeVar('_T')


@dataclass(frozen=True)
class FactorFamily:
    name: str
    members: tuple[str, ...]
    timing_version: int = 1
    prepare: Callable[[int, Sequence[str]], AbstractContextManager[None]] | None = None

    @cached_property
    def fingerprint(self) -> str:
        identity = json.dumps((self.name, sorted(self.members), self.timing_version))
        return sha256(identity.encode()).hexdigest()

    def context(self, date: int, members: Sequence[str]) -> AbstractContextManager[None]:
        return self.prepare(date, members) if self.prepare is not None else nullcontext()


_families: dict[str, FactorFamily] = {}
_by_member: dict[str, FactorFamily] = {}


def register_factor_family(family: FactorFamily) -> FactorFamily:
    """Register an explicit family alongside the definition of its calculators."""
    if not family.name or family.name.startswith('factor:') or family.name in _families:
        raise ValueError(f'Invalid or duplicate factor family name {family.name!r}')
    if not family.members or len(set(family.members)) != len(family.members):
        raise ValueError(f'Invalid members for factor family {family.name}: {family.members}')
    overlap = sorted(_by_member.keys() & set(family.members))
    if overlap:
        raise ValueError(f'Duplicate factor family membership for {", ".join(overlap)}')
    _families[family.name] = family
    _by_member.update((member, family) for member in family.members)
    return family


def validate_factor_families(calculators: Mapping[str, type[FactorCalculator]]) -> None:
    """Validate the installed declarations after all factor modules are imported."""
    for family in _families.values():
        missing = sorted(set(family.members) - calculators.keys())
        if missing:
            raise ValueError(f'Unknown members of factor family {family.name}: {", ".join(missing)}')
        levels = {member: calculators[member].level for member in family.members}
        if len(set(levels.values())) != 1 or any(calculators[member].meta_type != 'stock' for member in levels):
            raise ValueError(f'Factor family {family.name} must contain stocks from one level: {levels}')


@cache
def _singleton(name: str) -> FactorFamily:
    return FactorFamily(f'factor:{name}', (name,))


def factor_family(name: str) -> FactorFamily:
    family = _by_member.get(name)
    return family if family is not None else _singleton(name)


def group_factor_families(items: Iterable[_T], name_of: Callable[[_T], str]) -> dict[FactorFamily, list[_T]]:
    """Group a date's pending work, giving undeclared factors individual families."""
    groups: dict[FactorFamily, list[_T]] = {}
    for item in items:
        groups.setdefault(factor_family(name_of(item)), []).append(item)
    return groups
