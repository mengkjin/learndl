"""Genetic programming entry points for factor research."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

from .main import main

if TYPE_CHECKING:
    from .util.gp import GeneticProgramming as GeneticProgramming
    from .util.generator import gpGenerator as gpGenerator
    from .util.input import gpInput as gpInput

__getattr__, __dir__, _exports = lazy_exports(globals(), {
    '.util.gp': ('GeneticProgramming',),
    '.util.generator': ('gpGenerator',),
    '.util.input': ('gpInput',),
})

__all__ = ['main', 'GeneticProgramming', 'gpGenerator', 'gpInput']
