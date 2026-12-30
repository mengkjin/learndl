# Genetic programming strategy

[GP](../../src/res/experimental/gp/) uses DEAP to search for symbolic factors. It shares market data and numeric routines with the rest of the project. It has a separate training entry point and does not load the [RL experiments](../../src/res/experimental/rl/README.md).

## Entry point

Importing the package defers dataset and training imports. Operator discovery still initializes the primitive registry. The [research service](../architecture.md#研究服务) checks CUDA when a training run starts.

Run from the repository root in the project environment. Importing the package does not start a job.

```python
from src.res.experimental.gp import main, gpGenerator
from src.res.experimental.gp.func.primas import all_prim_names

operators = all_prim_names()
```

[Training](../../src/res/experimental/gp/main.py) requires the project CUDA checks to pass. Call `gp, profiler = main(job_id=job_id)` with an unused nonnegative integer. The [notebook](../../src/res/experimental/gp/gp_main.ipynb) contains separate examples for training, continuation and expression evaluation. Start a new kernel between jobs because training and recording use process-local singletons.

**Directory safety.** A fresh run can clear an existing job directory. `job_id=None` selects the shared `bendi` test directory. With `test_code=True` the smaller test parameters apply and a fresh run can delete the previous test output without prompting. Use a new job ID for exploratory training.

## Configuration

[gpParameters](../../src/res/experimental/gp/param/params.py) reads [params.yaml](../../configs/algo/gp/params.yaml) unless the numbered job supplies its own `params.yaml`. Test overrides apply before explicit keyword arguments.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `pop_num` | 3000 | Population size |
| `hof_num` | 500 | Hall-of-fame size (elites retained) |
| `n_iter` | 2 | Outer evolution iterations |
| `n_gen` | 3 | Generations per outer iteration |
| `max_depth` | 5 | Maximum expression tree depth |
| `cxpb` | 0.35 | Crossover probability |
| `mutpb` | 0.25 | Mutation probability |
| `select_offspring` | `'nsga2'` | Offspring selection:  `'best'`, `'2Tour'`, `'Tour'` or `'nsga2'` |
| `ir_floor` | 3.0 | Minimum IC ratio for an expression to survive |
| `corr_cap` | 0.6 | Max allowed pairwise correlation between retained elites |

## Inputs and operators

[gpInput](../../src/res/experimental/gp/util/input.py) assembles feature blocks, the sample masks and raw and residual labels. Check `gp_fac_list` and `gp_raw_list` in the selected configuration. The input mapping includes the following fields.

| Names | Source | Inputs |
| --- | --- | --- |
| `cp`, `op`, `hp`, `lp`, `vp` | `trade/day` | Close, open, high, low and VWAP |
| `turn`, `vol`, `amt`, `rtn` | `trade/day` | Turnover, volume, amount and percentage change |
| `bp`, `ep`, `dp` | `trade/day_val` | Inverse PB, inverse PE and dividend ratio |

[Primitive functions](../../src/res/experimental/gp/func/primas.py) include `add`, `signedpower`, `ts_rank` and `ts_corr`. The [typed primitive set](../../src/res/experimental/gp/util/primative.py) limits argument combinations and rolling windows. Use `all_prim_names()` to inspect the active registry.

## Evolution and selection

1. [GeneticProgramming](../../src/res/experimental/gp/util/gp.py) loads data and the expression history. At each outer iteration it prepares the toolbox and updates residual labels.
2. Each generation repopulates and normalizes the expression trees. [gpEvaluator](../../src/res/experimental/gp/util/evaluator.py) computes RankIC and RankIR for raw and residual labels, separately in sample and out of sample. The default `fitness_wgt` selects only in-sample residual metrics.
3. Valid individuals update the hall of fame. The selected offspring undergo crossover and mutation. Each generation records the next population, hall of fame and forbidden expressions.
4. Elite selection checks both absolute in-sample RankIR values against `ir_floor * ir_floor_decay ** i_iter`, then applies the correlation cap and the elite count limit.

## Results and continuation

[gpRecorder](../../src/res/experimental/gp/util/recorder.py) keeps the existing `PATH.rslt_gp / str(job_id)` layout. `logbook/` holds generation records and `historybook.pkl`. `tensors/` holds iteration tensors. `records/` holds result tables and supporting data. Use only trusted local joblib files. The reader resolves the previous `SyntaxRecord` class location in memory without rewriting logbooks.

To resume a numbered job, use its original ID with `main(job_id=job_id, start_iter=i, start_gen=g)`. At least one position must be positive. Verify the preceding generation or previous iteration summary exists before starting. Both positions are zero-based.

[gpGenerator](../../src/res/experimental/gp/util/generator.py) reconstructs saved expressions and combines factors. Its weighting choices are `ic`, `ir` and `ew`. Its estimation window is `insample` or `rolling`. Review discovered expressions under the [factor publication rules](factor_engine.md#definitions-and-publication) before using them in production.

Run the [import and logbook tests](../../tests/experimental/gp/test_records.py) with `.venv/bin/python -m unittest tests.experimental.gp.test_records`.
