# Project Infrastructure
**Purpose:** Machine config, path management, trading calendar, database I/O, logging, singletons, and numerical utility functions.
**Key source paths:** `src/proj/`, `src/shared/numeric/`
**Depends on:** nothing (bottom of the dependency stack)

---

## 1. Project Environment — `src/proj/env/`

Import all four top-level objects from the package:
```python
from src.proj.env import MACHINE, PATH, Const, Proj
```

---

Machine configuration and the automation path module locate their checkout using `src.shared.project_root.find_project_root` with their source file as the anchor. Checkout discovery uses the nearest directory containing `pyproject.toml` and `src/`. It can run before host configuration is loaded.

### `MACHINE` — `src/proj/env/machine.py`

The infrastructure reads the machine profile from the checkout's `.secret/machines.yaml` or `.secret/machines.json`. Existing profiles resolve through the local machine ID binding or a declared short hostname. Reading the profile leaves the files untouched. On an unknown host, register explicitly from the checkout.

```bash
python -m src.ops.launcher register-machine --name local-dev
```

Supply `--production-root "/path/to/production checkout"` to choose the storage root. It defaults to the registering checkout. Use `--python` to register the interpreter fallback for a checkout without `.venv`. Registration saves a host-specific launcher receipt that system Python can read before the project dependencies load. Binding an existing profile by `--name` preserves its settings. New profiles start with live updating, email and GPU-server settings disabled unless enabled explicitly. The registry can also supply a shared folder, license path and nickname.

**Key attributes:**
```python
MACHINE.name            # registered profile name
MACHINE.system_name     # 'linux' | 'windows' | 'macos'
MACHINE.main_path       # code checkout root
MACHINE.production_path # configured data, results and model root
MACHINE.config          # ConfFileLazyLoader — reads configs/ YAMLs by stem key
MACHINE.secret          # ConfFileLazyLoader — reads .secret/ YAMLs

MACHINE.cuda_server     # bool: is this a dedicated GPU server
MACHINE.python_path     # checkout launcher interpreter
MACHINE.share_folder    # Path | None: optional shared network folder
MACHINE.mosek_lic_path  # Path | None
MACHINE.updatable       # bool: may run live data updates
MACHINE.emailable       # bool: may send notification emails
MACHINE.nickname        # display name

MACHINE.belong_to_hfm   # bool: host name starts with hno/hpo
MACHINE.hfm_factor_dir  # Path | None: HFM shared alpha dir (HFM machines only)

MACHINE.platform_server # bool: name == 'mengkjin-server'
MACHINE.platform_coding # bool: is_macos

MACHINE.cpu_count       # os.cpu_count()
MACHINE.max_workers     # 40 on server, cpu_count elsewhere
MACHINE.best_device     # 'CUDA:<name>' | 'MPS' | 'CPU'
MACHINE.timezone        # local timezone object
MACHINE.utc8            # bool: timezone == Asia/Shanghai
```

**`ConfFileLazyLoader`** — used by `MACHINE.config` and `MACHINE.secret`:
```python
# Lazy-loads YAML/JSON from a root directory by slash-separated key path
MACHINE.config('preference/project')                     # returns full dict
MACHINE.config('preference/project', 'vb', default=1)   # nested lookup with fallback
MACHINE.config.get('strategy/model')                   # same as __call__
```
Files are loaded once and cached. Keys may be nested with `/` separators.

**Utility methods:**
```python
MACHINE.info()                          # dict of key attributes for display
MACHINE.machine_main_path('other-host') # Path: main_path of another machine from secrets
```

---

### `PATH` — `src/proj/env/path.py`

Use `PATH` for shared path resolution. `PATH.main` identifies the code checkout,
while `PATH.production` supplies the roots for data, models and results.
This matters when code runs from an isolated checkout. To isolate data and results too, give the new checkout its own production root. Path lookup is read-only. Application writers create the parent directories they use on first write. Legacy callers can still invoke `PATH.mkdir_path()` explicitly.

| Path | Role |
| --- | --- |
| `PATH.scpt`, `PATH.conf` | Pipeline scripts and configuration |
| `PATH.sched`, `PATH.sched_linear` | Active and linear schedule definitions |
| `PATH.db`, `PATH.datablock` | Database tables and prepared data blocks |
| `PATH.result`, `PATH.model` | Results and trained model builds |
| `PATH.resource`, `PATH.template` | Resources and templates |
| `PATH.logs` | Project logs under `.logs/` |
| `PATH.local`, `PATH.lc_share`, `PATH.lc_machine` | Local, locally shared and machine-specific state |

### `Const` — `src/proj/env/constant/`

Aggregate accessor for domain config trees. All sub-objects are `@singleton` instances.

```python
from src.proj.env import Const

Const.Pref        # Preference — project/interactive/logger/shell_opener config dicts
Const.Factor      # FactorConstants — factor sub-configs
Const.Model       # ModelConstants — model resume flags + strategy list
Const.TradingPort # TradingPortConstants — trading / backtest port lists
```

#### `Const.Pref` — `Preference`
Property-based lazy loads of `configs/preference/` YAML files:
```python
Const.Pref.project       # dict: general project preferences
Const.Pref.interactive   # dict: interactive app preferences
Const.Pref.logger        # dict: logger preferences
Const.Pref.shell_opener  # dict: shell opener preferences
```

#### `Const.Factor` — `FactorConstants`
```python
Const.Factor.UPDATE    # FactorUpdateConfig: start, end, step, init_date, target_dates
Const.Factor.RISK      # RiskModelConfig: market, style, indus, common factor lists
Const.Factor.BENCH     # BenchmarksConfig: availables, defaults, tests, categories, none
Const.Factor.TRADE     # TradeConfig: default(0.00035), harvest(0.002), yale(0.00035)
Const.Factor.ROUNDING  # RoundingConfig: weight(6), exposure(6), ret/turnover(8)
Const.Factor.OPTIM     # PortfolioOptimizationConfig: default, custom (from YAML)
Const.Factor.STOCK     # StockFactorDefinitionConfig: category taxonomy + validators
Const.Factor.FMP       # FMPConfig: creator dict

# Stock factor taxonomy helpers
Const.Factor.STOCK.category0          # list of top-level categories
Const.Factor.STOCK.category1          # dict: cat0 → list[cat1] | None
Const.Factor.STOCK.cat0_to_meta(c0)   # 'stock' | 'market' | 'affiliate' | 'pooling'
Const.Factor.STOCK.cat0_to_cat1(c0)   # allowed cat1 list
Const.Factor.STOCK.cat1_to_cat0(c1)   # reverse lookup
Const.Factor.STOCK.validate_categories(c0, c1)  # raises ValueError if invalid
```

#### `Const.Model` — `ModelConstants`
Resume flags read from `configs/model/default/`:
```python
Const.Model.resume_test         # False | 'last_model_date' | 'last_pred_date'
Const.Model.resume_fmp          # False | 'trailing_N' str
Const.Model.resume_fmp_account  # bool
Const.Model.resume_factor_perf  # bool
Const.Model.strategies          # dict: full strategy/model YAML
```

#### `Const.TradingPort` — `TradingPortConstants`
```python
Const.TradingPort.focused_ports   # list[str]: highlighted port names
Const.TradingPort.tracking_ports  # dict[str, dict]: live trading port specs
Const.TradingPort.backtest_ports  # dict[str, dict]: backtest port specs
```

---

### `Proj` — `src/proj/env/proj.py`

Non-instantiable static facade (metaclass `ProjMeta(NoInstanceMeta)`). Runtime state for verbosity, log files, and cross-module instance references.

```python
from src.proj.env import Proj

Proj.vb                 # Verbosity singleton — global verbosity level
Proj.silence            # Silence context manager
Proj.debug_mode         # bool (from configs/preference/project.yaml)
Proj.show_vb_level      # bool
Proj.instances          # InstanceCollection — trainer / account / factor handles
Proj.email_attachments  # UniqueFileList — files to attach on next email send
Proj.exit_files         # UniqueFileList — files to process on clean exit
Proj.version            # str: package __version__
Proj.log_writer         # LogWriterFile descriptor — current log TextIOWrapper | None

Proj.info()             # dict: MACHINE.info() merged with vb + log_writer
Proj.check_server_cuda(once_type='script')  # log an error once if a configured CUDA server has no CUDA
Proj.print_disk_info()  # show disk usage
```

#### `Verbosity` — `src/proj/env/verbosity.py`

Singleton. Controls how much a function prints. Levels: `always`(-99) < `min`(0) ≤ `vb` ≤ `max`(10) < `never`(99).

```python
vb = Proj.vb    # or: from src.proj.env.verbosity import Verbosity; vb = Verbosity()

vb.vb           # int: current global level (default 1)
vb.vb_level     # int | None: per-context override (set by WithVbLevel)

vb.set_vb(5)              # change global level
vb.ignore(vb_level=3)     # True if 3 > vb (suppress output)
vb.is_max_level           # bool: vb >= max

# Numeric comparison operators delegate to vb.vb
if vb >= 2: ...

# Context managers
with Verbosity.WithVbLevel(3): ...  # temporary vb_level for this block
with Verbosity.WithVB(5): ...       # temporary global vb, restored on exit

# Resolve symbolic levels
vb('max')     # → 10    vb('min') → 0
vb('never')   # → 99    vb('always') → -99
vb(None)      # → current vb
```

#### `InstanceCollection` — `src/proj/env/variable/ins.py`
Lazy descriptors returning cross-module singletons:
```python
Proj.instances.trainer   # BaseTrainer._trainer  (None if not running)
Proj.instances.account   # PortfolioAccount._account
Proj.instances.factor    # StockFactor._factor
Proj.instances.status()  # dict of non-None slots
```

#### `UniqueFileList` — `src/proj/env/variable/files.py`
Thread-safe deduplicated path list:
```python
Proj.email_attachments.append(path)
Proj.email_attachments.append(path, filename='model_data.xlsx')  # mail name only; disk name unchanged
Proj.email_attachments.extend(p1, p2)
Proj.email_attachments.pop_all()   # list[EmailAttachment]; clears paths and mail names
Proj.email_attachments.ban('tmp')  # reject paths containing 'tmp'
Proj.exit_files.insert(0, path)    # insert at front, deduplicating
```


## 2. Trading calendar

`CALENDAR` in `src/proj/cal/` provides trading-day conversions and the
update date. `CALENDAR.td(date, offset=...)` resolves a trading date,
`CALENDAR.tds(dates)` resolves a collection, and `CALENDAR.update_to()`
provides the date used by the current update schedule. Use the project
calendar for research windows and lags.

## 3. Database I/O

Import `DB`, `Load` and `Save` from `src.proj.db`. `DB` resolves the
source/key table layout and exposes table reads such as `load` and
`loads_pl`. File-format helpers live in the `io/` subpackage. Use the
table facade when the source/key and trading date identify the dataset.

### Dated partition paths

Under each database table directory, a daily partition is a regular file named
`YYYY/<table>.YYYYMMDD.feather`. The filename carries a valid calendar date and
its year matches the parent directory. The DB date listing, bounds and nearest
partition queries use that layout. Both `DB.dates` and `DB.paths` accept a
year without explicit start or end bounds. Reads skip a partition symlink or a symlinked
year directory. Flat trading and model portfolio stores use
the same leaf filename directly in the portfolio directory. Imports declare
their own source prefix and extension.

A name beginning with `.` anywhere below the table or portfolio root is reserved
for supporting files and directories. It does not contribute a business date.
Keep backups and temporary files outside the business partition tree, or use
hidden names so they cannot be mistaken for live partitions. Storage scans
count their space and file counts while deriving date ranges from business
filenames only.

### Flat business tables

Persist business tables as pandas or Polars DataFrames with unique single-level
string column names. Use explicit columns for `secid`, `minute` and
`factor_name`. A date can be carried by its documented partition. Use a named
value column for a one-column result. At the producer, remove a temporary
ordinal only after confirming that the business keys are already available.

The shared writer expands named index levels, verifies a duplicate key against
the same-named column, and omits a default row ordinal. Ambiguous index levels,
column labels and bare Series fail before publication. Feather, IPC, Parquet,
append, asynchronous saves and business Tar members use this rule. Append
reads raw rows and holds the output lock through replacement.

Pandas remains the default business backend. Shared readers normalize each old
or current partition before appending rows in the supplied path order. DB uses
its usual date resolution to build that path list. The explicit
partition key survives unless `override_existing_key=True`; partitions that
lack the requested key get it from the path mapping. Business reads perform
security code mapping once and preserve the existing financial version view.
For physical verification use Arrow readers with no business mapping. Existing
unknown unnamed indexes remain visible under their physical field names and
must be resolved before saving.

Use project table writers for new code. Dedicated report formats, frozen input
copies, model objects, NumPy maps and source evidence retain their own
protocols. See the [v0.8.20 migration and recovery runbook](../../scripts/.version_patch/README.md#v0820-business-table-migration).

## 4. Logging and shared helpers

Use `Logger` from `src.proj` or `src.proj.log`. Use its level-specific
methods in pipeline code. `Logger.Profiler` instruments expensive work.
Follow `src/proj/log/logfile.py` for sinks and filenames. `Proj.vb` governs
verbosity. Device handling and structured error helpers live under
`src/proj/util/functional/`.

## 6. Numerical Utilities — `src/shared/numeric/`

Infrastructure-level vectorized operations for numpy/tensor/pandas. No business logic.

### `src/shared/numeric/basic.py` — index operations
Common index-level operations on arrays and DataFrames:
```python
align_index(df1, df2)          # align two DataFrames to common index/columns
reindex_like(arr, src_idx, tgt_idx)  # reindex array from src to tgt index
isin_mask(arr, values)         # fast boolean mask: arr elements in values set
```

### `src/shared/numeric/tensor.py` — tensor operations (100+ functions)

The main numerical workhorse. All functions operate on `torch.Tensor` unless noted.

#### `TsRoller` — rolling window engine
```python
from src.shared.numeric.tensor import TsRoller

roller = TsRoller(window=20, min_periods=5)
roller.mean(x)        # rolling mean along time axis
roller.std(x)         # rolling std
roller.sum(x)         # rolling sum
roller.rank(x)        # rolling rank (returns [0,1])
roller.corr(x, y)     # rolling correlation between two tensors
roller.beta(x, y)     # rolling OLS beta
roller.apply(fn, x)   # rolling apply arbitrary function
```

All `TsRoller` methods preserve the input shape — output tensor has same `(N_secid, N_date, ...)` layout with NaN/0 for initial periods.

#### Selected standalone functions
```python
# Cross-sectional
cs_rank(x)            # cross-sectional rank normalized to [0,1]
cs_zscore(x)          # cross-sectional z-score
cs_demean(x)          # subtract cross-sectional mean

# Time-series
ts_delay(x, n)        # lag by n periods
ts_delta(x, n)        # x - ts_delay(x, n)
ts_pct_change(x, n)   # ts_delta / ts_delay

# Masking / filling
nan_fill(x, method)   # fill NaN: 'ffill', 'mean', 'zero'
nan_mask(x)           # bool tensor: True where NaN
finite_mask(x)        # True where finite (not NaN/Inf)

# Shape utilities
batch_apply(fn, x, batch_size)  # apply fn in batches to avoid OOM
```

### `src/shared/numeric/transform.py` — statistical transforms
```python
winsorize(x, pct=0.01)          # clip at [pct, 1-pct] quantiles
winsorize_std(x, n_std=3.0)     # clip beyond n_std standard deviations
ols(y, X)                       # OLS: returns (beta, resid, fitted)
cov(x, min_periods=20)          # rolling covariance matrix
neutralize(x, factors)          # OLS-residualize x against factors (cross-sectional)
```

### `src/shared/numeric/metric.py` — alpha evaluation metrics
```python
ic(pred, target)                # Pearson IC (cross-sectional)
rank_ic(pred, target)           # Spearman rank IC
ic_series(pred_df, target_df)   # IC time series → pd.Series
icir(ic_series)                 # IC Information Ratio
```

### `src/shared/numeric/linalg.py` — linear algebra
```python
symmetric_orth(A)               # symmetric orthogonalization of matrix A
                                # used for risk-model factor orthogonalization
```
