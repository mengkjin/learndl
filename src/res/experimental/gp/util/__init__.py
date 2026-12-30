"""Genetic programming tools, inputs and execution classes."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .memory import MemoryManager as MemoryManager
    from .timer import gpTimer as gpTimer
    from .primative import Primative as Primative
    from .fitness import FitnessObjectMin as FitnessObjectMin, gpFitness as gpFitness
    from .toolbox import BaseToolbox as BaseToolbox
    from .syntax import BaseIndividual as BaseIndividual, SyntaxRecord as SyntaxRecord
    from .recorder import gpRecorder as gpRecorder
    from .elite import EliteGroup as EliteGroup, EliteBlock as EliteBlock
    from .gp import GeneticProgramming as GeneticProgramming
    from .input import gpInput as gpInput
    from .generator import gpGenerator as gpGenerator

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.memory': ('MemoryManager',),
    '.timer': ('gpTimer',),
    '.primative': ('Primative',),
    '.fitness': ('FitnessObjectMin', 'gpFitness'),
    '.toolbox': ('BaseToolbox',),
    '.syntax': ('BaseIndividual', 'SyntaxRecord'),
    '.recorder': ('gpRecorder',),
    '.elite': ('EliteGroup', 'EliteBlock'),
    '.gp': ('GeneticProgramming',),
    '.input': ('gpInput',),
    '.generator': ('gpGenerator',),
})
