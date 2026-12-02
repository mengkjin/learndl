# Strategy Development Workflow

1. Add a calculator alongside comparable definitions in `src/res/factor/defs/`. Evaluate a small date range by following the [factor engine](../modules/factor_engine.md), then inspect coverage, missing values and the data available on each signal date.
2. Use `FactorAPI.fast_analyze(factor_name)` for an initial review and `FactorAPI.full_analyze(factor_name)` for detailed evaluation. Inspect IC, ICIR, quantile spreads and stability across held-out periods and universes.
3. If the signal is a model input, select it through the applicable input and schedule configuration. Follow the [training workflow](training_run.md) and evaluate out-of-sample predictions.
4. Define the portfolio in `configs/strategy/trading_port.yaml` by following an existing entry that matches the signal type. Find the configured name with `TradingAPI.available_ports(backtest=True)`, then use `TradingAPI.backtest(port_name_starter, start=..., end=...)` and `TradingAPI.analyze(port_name, start=..., end=...)`.
5. Review return, drawdown, turnover and sensitivity to costs, liquidity, suspensions and sample selection before adding tracking. See [trading and portfolio evaluation](../modules/trading.md) and the [daily update](daily_update.md).
