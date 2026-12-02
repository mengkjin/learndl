# Factor Engine

The factor engine lives under `src/res/factor/`. Calculate and validate factors separately from their use in model inputs or portfolio construction.

## Definitions and publication

- `calculator/factor_calc.py` implements `FactorCalculator` and its registry. Follow a sibling definition under `defs/` for the appropriate stock, market, affiliate or pooling calculator and implement `calc_factor(self, date)`. The base machinery wraps and validates results.
- `FactorCalculator.get(factor_name)` resolves a registered calculator. `Eval(date)` evaluates the calculator for inspection. `Load(date)` and `Loads(dates)` read published values. Keep a dry calculation separate from publication.
- `calculator/updater.py` owns batch updates. `FactorAPI` exposes distinct market, stock, affiliate, pooling and statistics updates. The [daily update](../workflows/daily_update.md) documents their dependency order.
- Stock updates and RCQuant night replay share UMR risk and return inputs within each worker's current target date. The worker builds inputs on demand for the factors assigned to that date and releases the scope before advancing or retrying. UMR new uses the pandas rolling mean for the regression's strict negative-risk count.

## Analysis and portfolio inputs

- `src/api/pkgs/factor.py` exposes `fast_analyze`, `full_analyze` and factor or FMP performance tests. Use `scripts/3_factor/.2_analyze.py` for script-based analysis and inspect the header for arguments.
- `util/classes/stock_factor.py` contains the `StockFactor` research wrapper. Follow the normalization settings of the caller before comparing results.
- `analytic/` provides performance checks and `fmp/` builds factor-model portfolios. Optimizer settings live under `configs/algo/opt_portfolio/`. Portfolio definitions live in `configs/strategy/trading_port.yaml`.

For a new signal, use the [strategy development workflow](../workflows/strategy_dev.md) and preserve point-in-time data availability during evaluation.
