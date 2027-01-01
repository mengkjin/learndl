# Factor Engine

The factor engine lives under `src/res/factor/`. Calculate and validate factors separately from their use in model inputs or portfolio construction.

## Definitions and publication

- `calculator/factor_calc.py` implements `FactorCalculator` and its registry. Follow a sibling definition under `defs/`, subclass the appropriate stock, market, affiliate or pooling calculator and implement `calc_factor(self, date: int)`. The metaclass registers concrete calculators. The base machinery wraps and validates results.
- Preserve the existing cleaning order where applied: forward-fill → winsorize → industry neutralize → z-score.
- A factor name identifies one calculator and remains its database key. Defining the same name a second time raises an error with both source locations. Reloading the original module replaces its calculator under the same name.
- `FactorCalculator.get(factor_name)` resolves a registered calculator. `Eval(date)` evaluates the calculator for inspection. `Load(date)` and `Loads(dates)` read published values. Keep a dry calculation separate from publication.
- `calculator/factor_storage.py` reads stored values and statistics. `calculator/publication.py` validates and publishes factors, and `calculator/pooling_weights.py` maintains combination weights.
- `calculator/updater.py` owns batch updates. `FactorAPI` exposes distinct market, stock, affiliate, pooling and statistics updates. The [daily update](../workflows/daily_update.md) documents their dependency order.
- FF3 computes daily market, value and size portfolio returns in one Polars aggregation before the per-stock NumPy regressions. The value and size spreads retain the date union of their two legs before the regression intersects the three series.

The five former per-category rollback methods and the unrestricted all-factor recalculation method have been removed. Use `UpdateAPI.rollback(last_trusted_date, source_bundle=...)` or the [unified rollback workflow](../workflows/daily_update.md#数据与因子回滚) to rebuild dependencies. Use `FactorUpdaterAPI.fix([...], start=..., end=...)` for explicitly selected factor repairs, or the market calculator's `recalculate(date)` for one market history.

### Daily listing coverage

A Tushare description refresh invalidates the listing source and the dated and undated security caches, including after a partial failure. Before saving a stock or pooling cross-section, the writer checks the complete key set against the description visible to its read snapshot, independently of the calculator's cached roster. The check uses SSE, SZSE and BSE membership from the listing day up to, but excluding, delisting. A skipped partition must pass the same check when verified. Missing, additional, duplicate or null keys block publication. A security may have a missing factor value under the calculator's usual coverage rules. This check does not reschedule historical dates.

### Batch and rollback validation

The updater selects the calculators and freezes each job's dates before dispatch. Worker payloads carry the planned dates. Reports must account for every job exactly once, with matching identity and counts, before the parent accepts the result. The empty-plan cache is used for unrestricted discovery. Explicit ranges and factor selections are resolved against the current inventory.

Stock and pooling publications require one row per security for the requested cross-section and use the calculator's value checks. Market updates validate the planned date and merge validated rows into history under the output lock. Statistics jobs publish valid available rows when forward returns are missing and report uncovered mature dates as incomplete. An overwrite counts only rows published by that attempt. An ordinary skipped factor write counts as complete when the existing output can be verified. A bounded rollback uses the same validators and requires full date coverage before publishing each statistics replacement.

## Forward return cutover

[`simple-compound-v2`](../../src/shared/numeric/return_version.py) identifies
the [simple-return product](data_pipeline.md#forward-returns).
Daily statistics use one day with lag 1 and weekly statistics use five days
with lag 1. Ordinary updates can read unmarked history and append new rows.
Only freshly computed or replaced dates receive `return_version`, independently of
`grouping_version`. Older rows keep a missing marker. An unknown non-null
version still stops the update. Rollback checks the new marker on the dates
it actually replaced. A period spanning the transition may mix both formulas.
Detailed evaluations can [resume existing caches](../workflows/training_run.md#resume-testing).
Incremental updates do not request historical recomputation.

A fully rebuilt production history requires separate approval. Keep the active
mixed outputs recoverable until the following checks pass.

1. Stop affected writers and readers, including queued repairs. Freeze factor
   values, mapped quotes, IPO references, predictions, configuration, active
   output roots and receipts. Inventory hashes, coverage and build identities.
2. In a separate data root, start with empty `factor_stats_daily` and
   `factor_stats_weekly` directories. Use only existing factor inputs and the
   approved mature dates. Rebuild both periods under the new code. Compare
   old and new formulas on identical inputs before comparing stored numbers.
   Check date keys, coverage, all version fields, groups and a second append.
3. Use separate copies of the selected model builds and saved predictions.
   Follow [resume testing](../workflows/training_run.md#resume-testing).
   Keep prior reports, plots, snapshots and completion receipts out of the
   new output set. Validate single-generation comparisons and FactorSeq folds.
   Missing predictions or unverified builds remain pending. No implicit fit.
4. After approval, switch the complete verified output sets and code in one
   maintenance window, restart processes with empty caches and check the
   first incremental write. To revert, stop writers again, quarantine new
   outputs and restore the old code **and** its matching roots and receipts.
   Verify hashes and a read-only sample before restarting. Older binaries
   do not enforce the new version checks.

## Point-in-time inputs and undefined ratios

- The market event `high_level_switch` starts each CITIC industry's 244-session warmup at its publication date. It reads `index_basic.list_date` and fills gaps in older catalogs from a versioned snapshot. Trading dates are aligned as integers before computing coverage. See the [historical repair workflow](../../configs/automation/README.md#continuous-data-maintenance).
- Financial snapshots select the latest actual disclosure on or before the observation date for each security and reporting period. Income, balance sheet and cash flow use `f_ann_date`. Financial indicators use `ann_date`. The numeric `update_flag` breaks ties within an announcement day. Dated security identity and a prior filing for the same period can resolve remaining conflicts. Mapped Beijing aliases are reconciled using the same statement evidence before the FCFE fallback below.
- For manual corrections, use the [financial PIT review workflow](../workflows/financial_pit_review.md) to verify evidence, dates and historical replay scope.
- The six `fcfetop_*` factors use the internally calculated FCFE series. The single-quarter and TTM factors start on 2019-05-06 and 2019-11-01, respectively. The associated rank factors start one or three years later and use the corresponding self-calculated window. Use these active dates when consuming legacy DataBlock snapshots. See the [continuous maintenance runbook](../../configs/automation/README.md#continuous-data-maintenance).
- For disputed fields, [financial reconciliation](../../src/data/loader/financial_reconciliation.py) checks the original announcement against the latest visible consolidated filing for that period. It accepts only one distinct candidate within half a unit of the published four-decimal precision. Different fields may match different rows.
- For `revenue_ps`, `diluted2_eps` and `ocfps`, the reference uses operating revenue, profit attributable to the parent, or net operating cash flow divided by the period-end shares. Use matching consolidated disclosures visible at the cutoff. A later revenue restatement may use the original balance sheet only when it is still the latest visible version for the same issuer, period and original announcement. Require one positive share count and a unique matching candidate. EPS and operating cash flow still require the same actual disclosure date.
- The balance sheet verifies liquidity, leverage and per-share ratios, plus tangible assets after deducting intangible assets, development costs, goodwill, long-term deferred expenses and deferred tax assets from parent equity. The income statement verifies EPS, gross profit and profit after non-recurring items.
- For ROIC, the candidate EBIT and invested capital must agree with the ratio calculated using visible opening capital and the tax rate from the income statement. Negative income tax expense contributes zero to that rate. For FCFE the first choice matches free cash flow plus borrowing less debt repayment, with FCFF matching the same cash-flow statement. When neither of two mapped Beijing aliases matches the absolute amounts, accept the unique current vendor symbol only if both different FCFF values imply the same net borrowing as the unique visible filing via FCFE minus FCFF. Otherwise keep the conflict missing. No past download is consulted. A restatement can affect a rolling snapshot only from its actual disclosure date.
- Income EBIT and EBITDA keep the vendor definitions. Reconcile tied rows using same-disclosure cash-flow amounts and the reviewed bank conventions. For research expenses check both the administrative and total expense ratios. The independent `computed_ebit` and `computed_ebitda` series are available for general enterprises from 2018Q3. See the [PIT review workflow](../workflows/financial_pit_review.md).
- Financial histories select the latest version visible at the factor date. Quarterly and TTM research queries can use estimated historical cumulative inputs while requiring an actual current filing. See the [interpolation rules](../workflows/financial_pit_review.md#历史序列与估算边界). Profit surprise, annual forecast bases and PEAD continue to use actual observations for the relevant report period. EP augmentation tests up to nine quarters and requires at least four complete observations.
- An unresolved value stays missing through interpolation and dependent transforms. The reader logs its security, field, period and announcement date. Quarter differences recover once both cumulative endpoints are usable. For cumulative income, cash flow, gross profit, adjusted profit, operating cash per share and FCFE, interim TTM uses current YTD plus the prior full year less the prior YTD. Annual observations use the annual amount. Only the first quarter starts from zero. Income-statement EBITDA uses half-year and annual filings.
- Core profit aligns all terms by issuer and report period. Missing costs keep the ratio missing. For general enterprises with administrative expenses and total costs disclosed before 2018 Q3, unitemized R&D contributes no extra expense to core profit. The raw R&D field stays missing.
- Changes use calendar quarters even for semiannual data. Announcement return factors require one or three complete trading sessions by the observation date. Historical queries exclude later residuals. CNE5 residuals use a security index in memory for both freshly calculated and stored sessions, including the specific-risk warmup.
- Fund holding snapshots use Polars to select the latest visible disclosure per reporting period, fund and security. A-share positions use the mapped security ID across ticker changes. Positions outside that universe keep their symbols so that separate holdings sharing a sentinel ID still count separately. Exact duplicates count once. Same-day versions with conflicting values are logged and excluded until a later unambiguous disclosure is visible. Other positions from earlier disclosures remain eligible, since later batches can contain only supplemental positions. Rank the ten largest visible positions per fund before filtering to A-shares. The two holding-change factors compare with a separately resolved snapshot 90 calendar days earlier.
- Multi-date reads return the requested dates. Historical valuation samples from the factor date backwards in trading sessions. Three-year valuation and dividend factors use intervals of 21 sessions. A factor with a prior-session quote shifts the selected dates before reading. The valuation series uses the financial snapshot and industry available on each observation date. Daily and historical EV use debt for banks and liabilities less cash for other companies, added to market capitalization.
- APM regresses individual half-session returns on market returns, then regresses the 20-session APM on 20-session momentum. Afternoon residuals below `1e-6` in magnitude are excluded before aggregation. Ratios with zero volume, zero volatility or unidentifiable scale are excluded before they enter downstream means, ranks or regressions. Valid signed financial denominators retain their units and sign.
- The [continuous maintenance](../../configs/automation/README.md#installation-and-maintenance) repairs the affected historical formulas, their dependent stock factors and production factor DataBlocks. It records value, statistics and block progress and preserves the prior files.

## Stock factor worker allocation

- Register related stock calculators with `FactorFamily` next to their definitions. Members must belong to the same level. A family can open a shared input context for the requested members of one target date. Each family runs in one process and one thread per attempt. UMR registers its eight calculators and shares risk and return inputs. The 12 holding factors share the current and comparison snapshots, stock aggregates and market weights. Each process can reuse up to three raw disclosure quarters keyed by the source file version. Continuous minute and holding replay uses the same context and saves its existing per-factor checkpoints.
- The updater finishes each level before the next. It assigns whole families on a single date and whole dates when several dates are pending. It starts with the longest estimated unit and assigns it to the lightest worker. `configs/preference/factor.yaml` controls the configured single-date and multiple-date process limits. A sole chunk runs in the current process.
- Local `factor_family_timings.sqlite3` under `PATH.app_db` keeps the last five successful stock-update durations for each family definition, member subset and execution mode. An undeclared factor gets its own single-member family. Bump a family's `timing_version` when changing its computational cost substantially. Member changes automatically start a new timing history. Daily logs report task discovery time and estimated and actual work by chunk.
- When enabled, parallel continuous factor replay estimates each pending date from its remaining families and shared preparation time. It balances consecutive trading dates across processes and keeps each family's requested members together. Each worker retains its own rolling window. Replay timings keep five successful samples per stage, worker profile and timing key in a separate table. The scheduler can use the daily timings to estimate work before replay samples exist.
- The parent process validates coverage, publishes results and records durable progress. A worker waits at each factor result until the parent acknowledges it. See the [continuous maintenance runbook](../../configs/automation/README.md#parallel-factor-replay) for limits, reading progress and resuming an in-flight repair.

## Analysis and portfolio inputs

Use `src.res.universe.UniverseMembers` for daily member rows and exclusion flags. Use `src.res.portfolio.Universe` for benchmark constituents and equal-weight portfolios. Only `top-1000` uses the [annual membership cache](../../src/res/portfolio/construction/annual_inputs.md). [Monthly snapshots](../../src/res/universe/prepared_universe.md) keep their own dependency checks.

Use [portfolio](../../src/res/portfolio/) for holdings, benchmarks and accounting,
[universe](../../src/res/universe/) for eligibility and prepared snapshots,
and [risk](../../src/res/risk/) for CNE5 and attribution. Use [daily alphas](../../src/res/core/alpha.py) for in-memory signals. Named
factors, predictions and sellside inputs are resolved by `AlphaComponent` in
`factor/alpha_source.py`. Factor analyses bind the resolver when they need named signals.
For direct construction pass `alpha_source=AlphaComponent` to `PortfolioBuilder`. Use
`src.res.factor.loader` for named or category-based factor blocks. See the
[domain boundaries](../architecture.md#研究模块与中间数据) for legacy paths.

- `src/api/pkgs/factor.py` exposes `fast_analyze`, `full_analyze` and factor or FMP performance tests. Use `scripts/3_factor/.2_analyze.py` for script-based analysis and inspect the header for arguments.
- `core/classes/stock_factor.py` contains the `StockFactor` research wrapper. Follow the normalization settings of the caller before comparing results.
- `analytic/` provides performance checks and binds factor inputs to [portfolio construction](../../src/res/portfolio/construction/). Account reports live in `src.res.portfolio.analytics`. Optimizer settings live under `configs/algo/opt_portfolio/`. Portfolio definitions live in `configs/strategy/trading_port.yaml`.

Replace `SomeFactor.FullTest(start, end)` with `test_stored_factor(SomeFactor, start, end)` from `src.api.pkgs.factor`.
It bounds the test by stored observations and rejects an empty range before starting a trainer.

For a new signal, use the [strategy development workflow](../workflows/strategy_dev.md) and preserve point-in-time data availability during evaluation.

Benchmark membership uses the listing interval on the snapshot date and the requested date. Projection removes inactive constituents before requesting returns and reallocates their weight proportionally among surviving members. Previously saved projections are also checked when read. The historical maintenance job for the 920985 filing rebuilds the affected production factors and CNE5 tables. Completed training reports and their saved statistics can be regenerated by rerunning the evaluation without its saved statistics.
