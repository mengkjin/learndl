# Annual portfolio inputs

[annual_store](annual_store.py) owns the manifest, validation, generation pointer and locks.
Use `snapshot()` to pin files while opening them. Writers enter `writer()` and
acquire its publication lock before the final check and pointer switch.
[annual_publish](annual_publish.py) builds, refreshes and verifies the partitions.
ST repair and rollback use these public interfaces. Training reads through
[AnnualPortfolioInputs](annual_inputs.py), which constructs portfolios only on demand.

The default training and test callback opens the annual portfolio files for the
years it needs. These files live under `PATH.interim / 'annual_portfolio_inputs'`.
Each published year contains two Feather tables sorted by date and security.
The market table contains industry and close-to-next-session close, open, and
VWAP returns. The membership table carries the existing top-1000 universe and
its exclusion flags.

The reader lazily loads the annual files. Requests for an uncovered date,
missing price, or nonconsecutive return use the existing daily data interfaces.
A missing universe date uses the daily universe with disk writes disabled.
Membership requests for other pools bypass the annual top-1000 cache.
An explicitly configured prepared universe uses its own source and freshness
checks for all requested dates, even when annual membership covers them.
Training and standalone resume testing never build or refresh these files.
Factor evaluation computes forward labels and loads risk exposures through the
live data interfaces. Forward labels are shared in memory within the callback.

Daily update rebuilds the latest year before resume testing. The first refresh
with data in a new year also completes the preceding year's last return.
A refresh after a gap rebuilds years from the last published coverage.
Publication replaces a small pointer atomically after validating the new files.
Market partitions must contain every locally available trading date for their
year. Membership partitions can be sparse when daily universe files are absent.
Readers retain open handles to their chosen files across publication and
cleanup. An interrupted build before the pointer switch leaves the old
generation available. A local refresh error is logged and the previous
generation remains available.

For a historical price, calendar, industry or universe correction, rebuild each
affected year explicitly. Include the preceding year if a corrected price
changes a December-to-January return.

```bash
.venv/bin/python scripts/2_data/.4_rebuild_annual_portfolio_inputs.py --year 2024 --year 2025
```

Omit `--year` to rebuild all locally available dates from 2017 onward. The
v0.7.30 patch seeds the new layout and removes the retired shared analysis
cache. The precomputed files can always be regenerated from the local sources.
