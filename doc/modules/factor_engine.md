# Factor Engine

The factor engine lives under `src/res/factor/`. Calculate and validate factors separately from their use in model inputs or portfolio construction.

## Definitions and publication

- `calculator/factor_calc.py` implements `FactorCalculator` and its registry. Follow a sibling definition under `defs/` for the appropriate stock, market, affiliate or pooling calculator and implement `calc_factor(self, date)`. The base machinery wraps and validates results.
- `FactorCalculator.get(factor_name)` resolves a registered calculator. `Eval(date)` evaluates the calculator for inspection. `Load(date)` and `Loads(dates)` read published values. Keep a dry calculation separate from publication.
- `calculator/updater.py` owns batch updates. `FactorAPI` exposes distinct market, stock, affiliate, pooling and statistics updates. The [daily update](../workflows/daily_update.md) documents their dependency order.
- FF3 computes daily market, value and size portfolio returns in one Polars aggregation before the per-stock NumPy regressions. The value and size spreads retain the date union of their two legs before the regression intersects the three series.

## Point-in-time inputs and undefined ratios

- The market event `high_level_switch` starts each CITIC industry's 244-session warmup at its publication date. It reads `index_basic.list_date` and fills gaps in older catalogs from a versioned snapshot. Trading dates are aligned as integers before computing coverage. See the [historical repair workflow](../../configs/automation/README.md#continuous-data-maintenance).
- Financial snapshots select the latest actual disclosure on or before the observation date for each security and reporting period. Income, balance sheet and cash flow use `f_ann_date`. Financial indicators use `ann_date`. The numeric `update_flag` breaks ties within an announcement day. Dated security identity and a prior filing for the same period can resolve remaining conflicts. If the requested field still disagrees, the reader logs the conflict and keeps it missing through interpolation and dependent transforms. Quarter differences recover once both cumulative endpoints are usable. A TTM sum recovers after the affected quarter leaves its four-quarter window.
- Fund holding snapshots use Polars to select the latest visible disclosure per reporting period, fund and security. Exact duplicates count once. Same-day versions with conflicting values are logged and excluded until a later unambiguous disclosure is visible. Other positions from earlier disclosures remain eligible, since later batches can contain only supplemental positions. Rank the ten largest visible positions per fund before filtering to A-shares. The two holding-change factors compare with a separately resolved snapshot 90 calendar days earlier.
- Multi-date reads return the requested dates. Historical valuation samples from the factor date backwards in trading sessions. Three-year valuation and dividend factors use intervals of 21 sessions. A factor with a prior-session quote shifts the selected dates before reading. The valuation series uses the financial snapshot and industry available on each observation date. Daily and historical EV use debt for banks and liabilities less cash for other companies, added to market capitalization.
- APM regresses individual half-session returns on market returns, then regresses the 20-session APM on 20-session momentum. Afternoon residuals below `1e-6` in magnitude are excluded before aggregation. Ratios with zero volume, zero volatility or unidentifiable scale are excluded before they enter downstream means, ranks or regressions. Valid signed financial denominators retain their units and sign.
- The [continuous maintenance](../../configs/automation/README.md#installation-and-maintenance) repairs the affected historical formulas, their dependent stock factors and production factor DataBlocks. It records value, statistics and block progress and preserves the prior files.

## Stock factor worker allocation

- Register related stock calculators with `FactorFamily` next to their definitions. Members must belong to the same level. A family can open a shared input context for the requested members of one target date. Each family runs in one process and one thread per attempt. UMR registers its eight calculators and shares risk and return inputs. The 12 holding factors share the current and comparison snapshots, stock aggregates and market weights. Each process can reuse up to three raw disclosure quarters keyed by the source file version. Continuous minute and holding replay uses the same context and saves its existing per-factor checkpoints.
- The updater finishes each level before the next. It assigns whole families on a single date and whole dates when several dates are pending. It starts with the longest estimated unit and assigns it to the lightest worker. `configs/preference/factor.yaml` controls the configured single-date and multiple-date process limits. A sole chunk runs in the current process.
- Local `factor_family_timings.sqlite3` under `PATH.app_db` keeps the last five successful stock-update durations for each family definition, member subset and execution mode. An undeclared factor gets its own single-member family. Bump a family's `timing_version` when changing its computational cost substantially. Member changes automatically start a new timing history. Daily logs report task discovery time and estimated and actual work by chunk.

## Analysis and portfolio inputs

- `src/api/pkgs/factor.py` exposes `fast_analyze`, `full_analyze` and factor or FMP performance tests. Use `scripts/3_factor/.2_analyze.py` for script-based analysis and inspect the header for arguments.
- `util/classes/stock_factor.py` contains the `StockFactor` research wrapper. Follow the normalization settings of the caller before comparing results.
- `analytic/` provides performance checks and `fmp/` builds factor-model portfolios. Optimizer settings live under `configs/algo/opt_portfolio/`. Portfolio definitions live in `configs/strategy/trading_port.yaml`.

For a new signal, use the [strategy development workflow](../workflows/strategy_dev.md) and preserve point-in-time data availability during evaluation.
