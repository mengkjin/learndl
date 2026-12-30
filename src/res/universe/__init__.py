"""Daily security universes, exclusion rules and prepared monthly snapshots."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports

if TYPE_CHECKING:
    from .universe import UniverseMembers as UniverseMembers, UniverseExclusions as UniverseExclusions
    from .prepared_universe import PreparedUniverse as PreparedUniverse
    from .snapshots import StaleUniverse as StaleUniverse, UniverseBuildReport as UniverseBuildReport

__getattr__, __dir__, __all__ = lazy_exports(globals(), {
    '.universe': ('UniverseMembers', 'UniverseExclusions'),
    '.prepared_universe': ('PreparedUniverse',),
    '.snapshots': ('StaleUniverse', 'UniverseBuildReport'),
})
