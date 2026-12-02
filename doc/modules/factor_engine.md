# Factor Engine

The factor engine lives under `src/res/factor/`. Calculate and validate factors separately from their use in model inputs or portfolio construction.

## Definitions and publication

- `calculator/factor_calc.py` implements `FactorCalculator` and its registry. Follow a sibling definition under `defs/` for the appropriate stock, market, affiliate or pooling calculator and implement `calc_factor(self, date)`. The base machinery wraps and validates results.
- `FactorCalculator.get(factor_name)` resolves a registered calculator. `Eval(date)` evaluates the calculator for inspection. `Load(date)` and `Loads(dates)` read published values. Keep a dry calculation separate from publication.
- `calculator/updater.py` owns batch updates. `FactorAPI` exposes distinct market, stock, affiliate, pooling and statistics updates. The [daily update](../workflows/daily_update.md) documents their dependency order.

## Stock factor worker allocation

- Register related stock calculators with `FactorFamily` next to their definitions. Members must belong to the same level. A family can open a shared input context for the requested members of one target date. Each family runs in one process and one thread per attempt. UMR registers its eight calculators and shares risk and return inputs. RCQuant night replay uses the same context and saves its existing per-factor checkpoints.
- The updater finishes each level before the next. It assigns whole families on a single date and whole dates when several dates are pending. It starts with the longest estimated unit and assigns it to the lightest worker. `configs/preference/factor.yaml` controls the configured single-date and multiple-date process limits. A sole chunk runs in the current process.
- Local `factor_family_timings.sqlite3` under `PATH.app_db` keeps the last five successful stock-update durations for each family definition, member subset and execution mode. An undeclared factor gets its own single-member family. Bump a family's `timing_version` when changing its computational cost substantially. Member changes automatically start a new timing history. Daily logs report task discovery time and estimated and actual work by chunk.

## Analysis and portfolio inputs

- `src/api/pkgs/factor.py` exposes `fast_analyze`, `full_analyze` and factor or FMP performance tests. Use `scripts/3_factor/.2_analyze.py` for script-based analysis and inspect the header for arguments.
- `util/classes/stock_factor.py` contains the `StockFactor` research wrapper. Follow the normalization settings of the caller before comparing results.
- `analytic/` provides performance checks and `fmp/` builds factor-model portfolios. Optimizer settings live under `configs/algo/opt_portfolio/`. Portfolio definitions live in `configs/strategy/trading_port.yaml`.

For a new signal, use the [strategy development workflow](../workflows/strategy_dev.md) and preserve point-in-time data availability during evaluation.
