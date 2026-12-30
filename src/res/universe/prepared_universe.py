"""Rebuild changed daily universe sources before publishing monthly snapshots."""
from __future__ import annotations

import time

from src.proj import Save

from .snapshots import UniverseSnapshots
from .universe import UniverseMembers, UniverseExclusions

__all__ = ['PreparedUniverse']


class PreparedUniverse(UniverseSnapshots):
    def prepare_from_sources(self, dates, *, verified_warning_history=False):
        """Regenerate only uncovered/revised days, then incrementally publish.

        Recomputing warning flags needs an explicit assertion of source coverage;
        sparse historical announcement files cannot certify a negative result.
        """
        dates = sorted(set(map(int, dates)))
        _, old = self.current()
        deps = self.dependencies(dates)
        sources = self.sources(dates)
        changed = [d for d in dates if old is None or
                   old['dependencies'].get(str(d)) != deps[str(d)] or
                   old['sources'].get(str(d)) != sources[str(d)]]
        started = time.perf_counter()
        if changed:
            if not verified_warning_history:
                raise ValueError('warning-history coverage must be verified before regenerating daily universes')
            from src.data import DATAVENDOR

            DATAVENDOR.INFO.clear_all()
            DATAVENDOR.TRADE.clear_all()
            for cache in UniverseExclusions._cache_exclusions.values():
                for date in changed:
                    cache.pop(date, None)
            UniverseExclusions.prepare_warnst(changed, refresh=True)
            universe = UniverseMembers(self.name)
            for date in changed:
                universe.get_universe_df(date, rebuild=True)
                UniverseMembers._cache_universes.get(self.name, {}).pop(date, None)
            Save.async_wait_all(caller_name='prepared_universe')
        source_seconds = time.perf_counter()-started
        report = self.prepare(dates, _regenerated=set(changed))
        report['source_finalize_seconds'] = source_seconds
        report['total_seconds'] += source_seconds
        return report
