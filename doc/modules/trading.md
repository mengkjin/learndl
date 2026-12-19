# Trading and Portfolio Evaluation

Portfolio definitions live in `configs/strategy/trading_port.yaml`. The `trading_ports` mapping configures tracking and the `backtest_ports` mapping configures simulation. Follow an existing entry of the same type for signal references, universe, rebalance frequency, benchmark and portfolio constraints.

## Public operations

`src.api.pkgs.TradingAPI` provides these entry points.

- `available_ports(backtest=True)` lists configured backtest names. Use `backtest=False` for tracking names.
- `backtest(port_name_starter, start=..., end=...)` runs analysis for matching backtest configurations. `analyze(port_name, start=..., end=...)` analyzes a named portfolio.
- `backtest_rebuild(port_name)` rebuilds a named backtest. `update()` updates tracking and runs the backtest manager according to the current project settings.

The artifact receiver can copy tracking CSV attachments from successful daily-update mail into a downstream input folder. See the [trading CSV delivery setup](../../runs/artifact_exchange/README.md#日更-trading_ports-附件交付).

## Implementation and evaluation

`src/res/trading/trading_port.py` defines `TradingPort`, `TrackingPort` and `BacktestPort`. They resolve portfolio and result directories and account, data and plot paths. The tracking and backtest managers in the same package orchestrate updates. Portfolio and account summaries are maintained by `SummaryAPI.update()`.

If a tracking portfolio has no current holdings, its name, date and configured
alpha appear in a warning in the daily conclusions. The CSV contains only
portfolios with current holdings. No CSV is attached when all are empty.
Historical analysis still runs and its last date may precede the update date.

For weekly portfolios (five trading sessions), a missing held price uses a zero return. The warning is suppressed from the recorded delisting date through seven calendar days afterward. It resumes on day eight. Active listings and unknown listing histories still warn immediately. The same window applies to the weekly factor-performance sample in model training.

The backtest update count includes portfolios that built a new dated position, including an all-cash position. The subsequent analysis runs for every configured backtest portfolio.

Check the configured signal, point-in-time availability, returns benchmark, costs, suspension handling and actual rebalance dates before comparing account curves. See the [strategy workflow](../workflows/strategy_dev.md) for the research sequence.
