# Data Pipeline (`src/data/`)

**Purpose:** Raw data acquisition, loading, caching, preprocessing, and DataBlock tensor construction.
Use `DateDataAccess` singleton classes or the `DATAVENDOR` facade for research queries.
**Key source path:** `src/data/`
**Depends on:** [project infra](project_infra.md)

Nightly maintenance fills historical gaps in CB, futures and ETF minute tables
within the RCQuant evening window. Continuous maintenance handles local historical
minute consumers and factor repairs. It waits at safe checkpoints for daily,
weekly and nightly work, then resumes in the same process. While an ordinary
Git update is waiting for other tasks to finish, continuous maintenance can
keep computing. It yields at a checkpoint when its own leases are the last
ones Git needs, then resumes after checkout verification. See the
[data maintenance runbook](../../configs/automation/README.md#installation-and-maintenance).

---

## Database directory names since v0.7.22

Active database directories keep the `DB_` prefix and use business names.
The old logical names remain valid in the DB API, including reads and writes
from saved configurations.

- `DB_trade_ts` → `DB_trade`, `DB_labels_ts` → `DB_labels`, `DB_benchmark_ts` → `DB_benchmark`
- `DB_membership_ts` → `DB_membership`, `DB_financial_ts` → `DB_financial`, `DB_holding_ts` → `DB_holding`
- `DB_analyst_ts` → `DB_analyst`, `DB_index_daily_ts` → `DB_index_daily`, `DB_information_ts` → `DB_information`

The DB API rejects explicit requests for `trade_js`, `labels_js`, `benchmark_js`
and `information_js`. The old trade and benchmark fallback sources have been
removed. The `use_alt` argument remains accepted.

Apply patch `0.7.22/001` via the [version patch runner](../../scripts/.version_patch/README.md)
on each existing data host in a maintenance window. Stop external data writers
before upgrading. The patch renames active directories on their filesystem and
moves any remaining JS directories to `data/DataBase/.retired-0.7.22/`.
Absent databases are recorded as absent on the host. If both old and new directories
exist for a database, review the contents and resolve the conflict before retrying.
The attempt's `database-directories.json` records paths and directory identities.

While the patch is pending, earlier patches and admitted jobs can use an existing
legacy directory until the new directory is in place. After the patch succeeds,
verify the date coverage and sample values for daily and minute quotes, labels and
benchmark weights, and check that an incremental update writes to the new path.
The next raw DataBlock cache build uses the new names. Existing prepared training
blocks can still be read, and path-keyed dependency snapshots refresh through their
normal update jobs.

### Raw cache migration in v0.7.24

Patch `0.7.24/001` handles `trade_ts.day` and `trade_ts.day_val` under
`PATH.datablock/raw`. Stop external writers for the maintenance window. When
the legacy dump covers every canonical field and security, it is renamed in
place. Business reads fetch additional dates from the local database on demand.
A canonical-only host keeps its existing dump.

If a canonical dump contains additional fields or securities, the patch stages
an mmap containing the union of the input axes. It copies one date at a time,
using legacy values for overlapping cells and retaining canonical-only cells.
For dates whose cached fields cover only part of the union it also reads the
local source table. A missing source date stops the patch with both inputs
available for retry. The staged dump is validated before the originals are
retired. A retry resumes an interrupted publication under the same patch ID.

Both earlier success receipts remain valid. On hosts that ran the intermediate
rename-only revision (patch SHA-256 starting with `9d871c4e`), compare the two
affected caches with their local source tables for historical dates. If fields
were lost, stop cache writers, move the affected canonical dumps (all formats)
to a backup directory, then reload the affected dates from the verified
source tables and compare their values before restarting writers.

The DB facade and frame/block loaders resolve legacy source aliases. RCQuant
also recognizes old paths in pending publications and compression receipts.
Preserve those receipt identifiers and historical patch bytes. Prepared
model blocks use input keys independent of these database source names.


---

## 1. Package Overview & Directory Map

```
src/data/
├── containers/
│   ├── data_block.py           # DataBlock, axis alignment and preprocessing locks
│   ├── block_array.py          # Frame conversion and feature-aware filling
│   ├── block_storage.py        # Dump formats, raw-cache reads and writes
│   ├── datacache.py            # DataCache (disk-backed torch cache)
│   └── nd.py                   # NdData (n-dim array + coordinates)
├── util/              # Data transformation helpers
│   ├── df_collection.py        # DFCollection, PLDFCollection
│   ├── stock_info.py           # InfoDataAccess → INFO singleton
│   └── transform.py            # secid_adjust, trade_min_*, adjust_precision
├── loader/            # Singleton data access objects
│   ├── access.py               # DateDataAccess (abstract base)
│   ├── trade_data.py           # TradeDataAccess → TRADE
│   ├── financial_data.py       # FDataAccess subclasses → BS/IS/CF/INDI/FINA, FinData
│   ├── analyst.py              # AnalystDataAccess → ANALYST
│   ├── model_data.py           # RiskModelAccess → RISK
│   ├── min_kline.py            # MinKLineAccess → MKLINE
│   ├── exposure.py             # ExposureAccess → EXPO
│   ├── data_vendor.py          # DataVendor → DATAVENDOR (facade)
│   └── loader.py               # BlockLoader and FrameLoader
├── preprocess/        # Preprocessing pipeline
│   ├── core.py                 # PreProcessorMeta, PreProcessorProperty, PreProcessor hierarchy
│   ├── jepa.py                 # Stock JEPA ridge prior from an existing daily panel
│   ├── jepa_full.py            # Causal stock and market descriptors for full Stock JEPA
│   ├── jepa_ridge.py           # Expanding path statistics and ridge calibration
│   └── processors/             # PrePro_* concrete subclasses + PrePros accessor
├── transform/         # ST, prices, multi-day bars and minute features
├── update/            # Update contracts and external download orchestration
│   ├── updater.py              # CoreDataUpdater and SellsideDataUpdater
│   ├── basic.py                # BasicCustomUpdater with class-bound logging
│   └── hfm/                   # JSDataUpdater (JinMeng terminal → server pipeline)
├── download/          # External data acquisition
│   ├── tushare/                # TushareDataDownloader + 9 task files
│   ├── sellside/               # SellsideSQLDownloader, SellsideFTPDownloader
│   └── other_source/          # BaoStock 5min, RiceQuant minute bars
└── crawler/           # Web crawlers
    └── announcement/           # AnnouncementAgent (exchange disclosure crawling)
```

---

## 2. Core Data Container — `DataBlock`

**4D tensor:** `(N_secid, N_date, N_inday, N_feature)`

```python
from src.data.containers import DataBlock

# Construction
block = DataBlock(values, secid, date, feature)          # direct
block = DataBlock.from_pandas(df)                        # long-format MultiIndex DataFrame
block = DataBlock.from_polars(df)                        # Polars DataFrame
block = DataBlock.load_raw('trade', 'day', start, end) # from DB (with caching)
block = DataBlock.load_preprocess('day', 'fit')

# Axes
block.values   # torch.Tensor, shape (N_secid, N_date, N_inday, N_feature)
block.secid    # np.ndarray[int]   — stock identifiers
block.date     # np.ndarray[int]   — trading dates (yyyyMMdd)
block.feature  # np.ndarray[str]   — feature names
block.inday    # np.arange(N_inday) — intra-day bar indices

# Alignment (returns aligned copy or modifies in-place)
block.align_secid(secid, inplace=False)
block.align_date(date, inplace=False)
block.align_feature(feature, inplace=False)
block.align_secid_date(secid, date, inplace=False)   # faster combined

# Merging
merged = DataBlock.merge([blk1, blk2],
    secid_method='union', date_method='union',
    inday_method='check', feature_method='stack')

# Slicing
values = block.loc(secid=[...], date=[...], feature=[...])  # positional index match
sub    = block.subset(secid=[...], date=[...])               # returns new block

# Transforms
block.adjust_price()       # multiply prices by adjfactor
block.adjust_volume()      # scale volume/amount
block.ffill()              # forward-fill NaN along date axis
block.mask_values({'list_dt': 91})  # blank pre-listing observations
block.fillna(0)

# Persistence
block.save_dump()          # requires flags: category='preprocess'/'raw', etc.
block = DataBlock.load_preprocess('day', 'fit')

# Normalisation
# Normalization implementation: src/data/preprocess/hist_norm.py

# Conversion
df = block.to_dataframe()  # → pd.DataFrame MultiIndex [secid, date]
```

---

## 3. Supporting Containers

### `NdData` (`src/data/containers/nd.py`)
N-dimensional wrapper pairing a numpy/torch array with per-axis coordinate arrays.
Used internally as an intermediate representation in `DataBlock.from_pandas`.

### `DFCollection` / `PLDFCollection` (`src/data/util/df_collection.py`)
Thread-safe date-keyed in-memory DataFrame caches.
- `DFCollection`: pandas backend; lazy-merges into a `long_frame` on multi-date access.
- `PLDFCollection`: Polars backend; stores per-date `pl.DataFrame` objects.

### `DataCache` (`src/data/containers/datacache.py`)
Disk-backed persistent cache for `ModuleData` aligned blocks.
Saves data as `torch.save` files with a JSON metadata index.

---

## 4. `DateDataAccess` Singletons

All singletons are imported from `src.data.loader` or via `DATAVENDOR`.

### Abstract base: `DateDataAccess` (`loader/access.py`)
Maintains `DFCollection` / `PLDFCollection` caches per data type.
Key method: `get_specific_data(start, end, data_type, field, prev=True, mask=False, pivot=False)` — the standard PIT (point-in-time) query pattern.

### `TRADE` — `TradeDataAccess` (`loader/trade_data.py`)
```python
from src.data.loader import TRADE

TRADE.get_quotes(start, end, field, adj_price=True)   # adjusted OHLCV
TRADE.get_returns(start, end, return_type='close')    # return_type: close/vwap/open/intraday/overnight
TRADE.get_volumes(start, end, volume_type='amount')
TRADE.get_turnovers(start, end, turnover_type='fr')
TRADE.get_mv(start, end, mv_type='circ_mv')
TRADE.get_market_return(start, end)
TRADE.get_market_amount(start, end)
```

Open and VWAP returns use the same DB-mapped security on the immediately
preceding exchange session, including for the first requested date. Each
quote uses its [effective factor](../../src/data/util/prices/factors.py) once.
A missing row, nonpositive or nonfinite price breaks the pair. An IPO or
resumption without a prior quote has no return. A partial suspension with
valid quotes can form a pair. This query does not carry halted prices like
the portfolio panel. Long output retains the quote, effective factor, adjusted
price `adjp` and `pctchange` in decimal units. Wide output pivots the return.
The optional 21-session listing mask applies after calculation.
Close uses reported percentage change divided by 100. Intraday and overnight
use close/open and open/preclose respectively, less one. Market returns
weight only finite returns by positive finite prior-session floating cap,
with a missing result if no weight qualifies.

### `INFO` — `InfoDataAccess` (`util/stock_info.py`)
```python
from src.data.util import INFO

INFO.get_secid(date)           # listed secids on a date
INFO.get_desc(date)            # listing description DataFrame
INFO.get_st(date)              # ST/suspended stocks
INFO.get_indus(date)           # Tushare L2 industry classification
INFO.mask_list_dt(df)          # blank pre-IPO observations in a DataFrame
INFO.add_indus(df, date)       # join industry onto a DataFrame
```

### `RISK` — `RiskModelAccess` (`loader/model_data.py`)
```python
from src.data.loader import RISK

RISK.get_exp(date)             # factor exposures
RISK.get_res(date)             # residual returns
RISK.get_exret(start, end)     # cumulative residual (alpha) returns
```

### Financial statement singletons (`loader/financial_data.py`)

Early cash-flow filings are sparse in the local archive. A single-period read of an empty `financial.cashflow` table raises the usual empty-table diagnostic starting with the 2005-06-30 reporting period. Earlier filings are returned whenever available.

`DATAVENDOR` loads reviewed supplements from `<table>/<secid>.json` at startup. Grouping by security keeps an issuer's original disclosures, restatements and evidence together. The `filings` array has one item for each reporting period and daily PIT availability date. Financial queries apply only the supplements for the requested reporting periods, matching the source partition layout. The loader also accepts older single-filing JSON files and `fields.csv`. Duplicate filings or field corrections across formats fail at startup. Deploy the data files with the matching reader. See the [supplement directory](../../.resources/default_data/supplement/financial) and the [financial PIT review workflow](../workflows/financial_pit_review.md#按证券归档按报告期读取).

For consolidated general enterprises from 2018Q3, use `IS.acc('computed_ebit', date)`
or `FinData('computed_ebitda@ttm')` for the project definitions. EBIT adds
nonnegative, separately disclosed interest expense to profit before tax.
EBITDA adds fixed-asset depreciation, intangible and long-term prepaid
expense amortization, plus separately reported right-of-use depreciation.
The first three cash-flow amounts must all be available. Require the same
issuer, period and actual disclosure date. EBITDA TTM uses half-year and
annual observations. Existing `ebit` and `ebitda` queries keep their vendor
definitions. [Income reconciliation](../workflows/financial_pit_review.md)
checks tied candidates before marking a field unavailable.

`FinData` supports `fcf@acc`, `fcff@qtr`, `fcfe@ttm` and the other
cumulative, quarterly and TTM combinations. Calculation starts with
2018Q3 general-enterprise consolidated cash-flow statements. FCFF
subtracts the estimated interest tax shield from operating cash flow
less cash CapEx. FCFE subtracts disclosed interest expense as a proxy for
cash interest and adds net borrowing, including bond proceeds. Income
statement and cash-flow inputs must match the visible disclosure date.
Financing details can be zero when the subtotals and full cash-flow
movement reconcile. A blank section on both sides of financing and
missing interest are left unavailable. Vendor observations remain
accessible via explicit `indi@fcff@acc` and `indi@fcfe@acc` queries.

In the reviewed PIT view, if the top vendor rows agree on every other
business field, a general enterprise can still use the common inputs
from 2018Q3 onwards. Only the disputed vendor fields are unavailable.
For cash-flow statements the field is `free_cashflow`. For indicators it
can be one or more of `fcff`, `fcfe`, `fcff_ps` and `fcfe_ps`. Indicator
rows require a visible general-enterprise consolidated cash-flow statement
for the same issuer, period and vendor disclosure day. The audit checks
cash-flow visibility and template changes again at each boundary.
See the [evidence rules](../workflows/financial_pit_review.md#自由现金流和每股营收).

The free cash flow reader applies reviewed fields to the matching actual
disclosure. A later field-only review without a matching statement blocks
that input until a compatible filing arrives. Excluded or withdrawn financing
lines cannot count as zero. For equally ranked rows, a missing interest
expense can be recovered from a single nonnegative amount only if revenue,
finance costs, total profit and net income are present and identical, with
matching income tax (including shared missingness). Zero and blank financing
details or FX adjustments are equivalent only when each candidate reconciles.
Unresolved tax inputs block FCFF, financing inputs block FCFE and interest
blocks both. FCF remains available when its own two inputs are valid.

[Issuer history](../../.resources/default_data/mapping/financial/issuer_history.csv) bridges reports for periods before the successor listing. Financial queries use the old ID until listing and the successor ID from listing. The trading universe and quotes keep their own identities.

For a ticker change on the same exchange, use the [security ID mapping](../../.resources/default_data/mapping/code/secid.json).
For example, historical 837821.BJ and current 920821.BJ both identify 则成电子,
listed on the Beijing exchange on 2022-07-06. The shared DB reader aligns the
security ID in historical factors, trades and filings while preserving the
original source ticker. Check the old and new listing records before adding a mapping.

### 缺失复权因子的处理

[有效因子](../../src/data/util/prices/factors.py)只处理有行情行的空值。按映射证券和本次上市期，
沿交易日向前查最近已知的正有限因子。查询窗首、跨年和稀疏日期都要查窗外或中间省略的报价。
项目历史起点为 19970101，首个交易日为 19970102。到达起点或上市日仍无锚时取 1。
无该证券的日期可跳过，所需历史分区缺失或映射重键时报错。非空的 1 保留，非正及无穷值不作为锚。
前填不能补造除权事件。除权日缺失仍告警。隔离回放先把已可见、逐键核准且原行和控制行吻合的补充应用到行情副本，随后才解析有效因子。先取当日核准值，其次取当日原报非空值，仍空才沿本次上市期前填（含历史核准锚），无锚才取 1。原报已追平或变化时停止覆盖并列入核对。普通 DB 不加载事后修订。新鲜原报无需另加补充。

`TRADE.get_adjfactor`、`get_trd` 与 `get_quotes(adj_price=False)` 保留原报。
复权的 `get_quotes` 同时请求因子时返回生效值。五价生成、多日 K 线、日周块、dayohlcv、
华泰面板与实验快照共用这一规则。停牌缺行由 adjprice 按列沿用上日价格，不能跨上市期。
adjprice 回执对查过的历史日增加 `factor_day_日期` 输入，Alpha158 写入前复核窗外锚点。
DataBlock 读取 trade.day 全列或显式请求 adjfactor 时绕开只按日期判断的磁盘缓存，
从 DB 读当前行情。非空源完全缺少因子列时中止，列内缺值仍按同主体规则处理。已发布价格、
预处理块、训练快照和进程内存不会因本规则自动更新。历史切换须核对新旧输入版本。

Daily quote publication checks for duplicate securities after applying ticker aliases.
When a historical rebuild passes the previous panel directly to `calc_adjprice`,
the function maps its security IDs before filtering listings and carrying halted
prices. Conflicting rows for one mapped ID still stop the calculation.
For the 837821.BJ to 920821.BJ transition, the `market_ticker_alias` maintenance job
checks the stale adjusted-price row against the last old-ticker session and verifies
the current row against each session's source quote. It also checks the affected
three-day and open/VWAP labels against the corrected price endpoints before
removing the stale zero-return rows. It reads the original security ID from
either a column or a named index. Routine label publication checks mapped IDs
and shares a per-partition writer lock with the repair. The repair records
individual file receipts and keeps the originals in the partition backup
directories. See the [daily verification steps](../workflows/daily_update.md).

### 复权因子补充与隔离读取

[存量补充](../../.resources/default_data/supplement/adjfactor/records.json)按证券、事件、交易日显式记录。2027-01-01 复核后以首批 240 股实发的供应商修订为准。按映射证券和交易日比对，删除完整重合的 253 案、2,299 个证券日，包括同案的旧待审版，审阅清单同步去掉 32 项 B2/M。历史版本见 `db6b6acc` 和[逐键复核](../workflows/history_price_evidence.md)。不得再次把旧绝对值叠到已换基的行情上。首批历史影响仍计入所有下游窗口。

现行目录从北京审阅日 20270103 起只收录两项核准补充。主簿仅余 920305 的 20251031，另一份为旧上港集箱首个锚点。见[后续实发与撤销](../workflows/history_price_evidence.md#核定样本与独立补充)。[旧版审计包](../../.resources/default_data/audit/adjfactor/20270102/)保存三份旧簿、原报、审阅表和摘要。复核旧日期须显式指定该版本及其证据，禁止运行时自动回退。原主簿在 20270101 可见 173 个证券日，20270102 含金浦 A4 共 507 个证券日。

历史审阅中，A5 记录前收连续且有两端报价支持的异常往返。B3 记录停牌期间除息且复牌后延迟调整，逐次核对实施公告、登记和除息日、每股现金、前收及后来实际观察到的因子。多次分红分别核定，不从最后一个因子倒推全部历史。两类均校验明细摘要、前序报价、恢复报价及其后两份佐证，最后一份不得越过冻结截止日。只覆盖明确列出的实存行，恢复日保持原报。

**按单日、区间和锚点计数。** 两项补充合计覆盖 801 个证券日，其中 2 个键直接覆盖，799 个键仅沿用此前锚点。证据行不计作指令。待核、撤销和被替代的修订存入独立审计包，发布记录单列在[实发清单](../../.resources/default_data/maintenance/adjfactor_published_20270102.csv)。[日更隔离补算及日报](../workflows/adjfactor_daily.md)独立取证，禁止由告警自动产生补充值。

- schema 2 的非空错值用 ranges。单日只写 date 和 value。连续相同核定值用 start、end、count、value，首尾均含，count 为实存报价数。现行版必须自含核准值。旧版可按 ranges_from 查同案历史修订，金浦 334 笔属已撤补的历史例。
- 每簿的 proofs_sha256 绑定 [evidence 目录](../../.resources/default_data/supplement/adjfactor/evidence/)下同名 CSV 原件。每个 case 和 trade_date 唯一，另存 original、digest，不含补充值。只按已取证的实际报价日匹配，停牌空档不生成报价，新增供应商行不外推。区间缺失、重叠、行数或摘要不符均拒绝。历史 schema 1 的逐日报价仍供旧主簿取证。
- 连续空值采用事件日锚点，仅在权益或核准值改变时另设锚。后续空值走正常的同上市期前填。非空原报会终止前填，遇到供应商已补或改报，应复核证据。原始行情、常规日更和已封存快照不改写。

以下为删除前的取证过程。首批为服务器
20261231_v1 样本中的 303 件，涉及 302 只证券、29 个交易日、404 个证券日。
原始版本保留 revision 1 待核原文，revision 2 为 2026 年 12 月 31 日核定版，北京时间 2027 年 1 月 1 日起可见。
snapshot 对应该批 inventory.json 的 digest。取证文件位于本机
`results/custom/adjfactor_governance/20261231_supplement_v3/`，按 files.sha256 核对
cases.csv 和 observations.csv，后者另含 303 个恢复日对照。
另取服务器同一清单的上市区间、原始报价、实施分红及送转前后股本，在本机
`results/custom/adjfactor_governance/20261231_review_v4/` 留存 snapshot.json 和 event_checks.csv。
review_snapshot 为前一文件的 SHA-256。逐事件核对前两次、恢复日及随后两次实际报价，逐日核对涨跌幅、
前收连续性与原行摘要。核定仅解决所列日期的连续性，不能由此断言其他时期的绝对因子准确。

- A1 单日往返 277 行、A2 换码 5 行、A3 恢复报价后归 1 共 13 行。未发现区间内实施除权或前收断点，
  两侧因子一致。302132 以 300114 的最后一笔前序报价核验，恢复日排除。
- B1 迟调 15 件、109 行。实施公告早于除权日，登记日与前序报价一致，仅除权日发生前收调整。
  920300 与 430300 的同次派息按一次核对。001323、300708 用实际股本变化复核送转。
  参考前收偏差至多半分，取供应商追上日实测因子后连续性残差绝对值最大约 1.51 基点。
  比率只用于交叉验证，补充值均来自已观察到的供应商原值。

首批证据最早可用日设为恢复日的下一日历日，核定还受实际审阅时间限制。

[第二批审阅清单](../../.resources/default_data/audit/adjfactor/20270102/review.csv)现存 247 项。原 279 项的观察边界和原因可在上述提交复核。
review 与 conclusion 为复核结论。原 confirmed 的 32 项曾在 records.json 逐日列值，现已全部由供应商修订覆盖。
原两批合计 2,472 个证券日，覆盖 321 只证券、271 个交易日。
第二批的可见下限还晚于恢复后两次非空报价。取证目录为本机
`results/custom/adjfactor_governance/20261231_review_279/`。review_279 记录各证据文件摘要。
公告依据是既有交易所公告索引的日期、标题和链接，另核对实际股本或实施分红、前收及涨跌幅。

- B2 的 17 项重整转增、1 项配股及 2 项无报价期间实施权益分派，均只在恢复报价时出现一次前收断点。
  最后一次追上日的实测值能衔接该断点。逐行核定此前 2,030 条实存报价，排除 16 个无报价证券日。
  公告 followup 可在复牌当日发布，仅作事后佐证，不能倒推开盘时已知。
- M 的 12 项共 38 行，限除权日至下一有效因子出现前的空值。original 显式为 null，摘要中的缺失因子用
  nan 表示。除前序报价与恢复日外，另核最后一个非空因子所在原行。600018 旧上市主体 5 项没有可用因子锚点，
  不能借用同代码新主体的报价。
- C 的 206 项、D 的 36 项最初只登记断点。D 中 9 项与 C 同股联审。未核定应修订哪一侧或逐日值时，
  不得把日期范围、比率、按首笔归一的诊断对照或检测输出直接用作覆盖。

金浦钛业的两条 D 观察已合并为一次 A4 往返核定。2021-01-07 至 2022-05-27 逐笔指定
334 个供应商重取值 4.5595。2021-01-06 原值同为 4.5595，2022-05-30 退出日保留原值 4.56。
只在 A4 核定材料中检查三位小数舍入关系，读取时仍精确匹配退出日原值和摘要。不得仅凭舍入差自动选行。
另核逐日清单摘要、首尾前收和重取文件出处。A4 已按供应商实发撤销。2020-01-02 的基准跳变另案待核，早期反推补充已撤销。
按删除前的清单，北京时间 2027-01-02 起主表共 2,806 个证券日、605 个交易日、322 只证券，独立旧主体补充另计。
服务器隔离验收目录为 `results/custom/adjfactor_governance/20270101_jinpu/`。其中的预演文件
基于服务器已有版本，仅核对新增案例，不能替换工作区完整补充或沿用其他批次的冻结摘要。

`src.data.util.prices.supplement.AdjfactorBook` 固定一份输入及其摘要。
`read(date, asof=...)` 在内存返回映射后的行情、实际覆盖代码及待查原因。
默认仅选择当时已核定的记录。`preview=True` 仅供隔离审阅，仍受证据可见日限制。
保持原始行情、常规 DB 读取、adjprice 和生产下游不变。两批共用以下约束。

- 校验时将单日和区间与原报证据对齐为 trade_date、original、value、digest。每个证券日同一 revision 唯一。
  逐行核对物理代码、映射代码及来源摘要。摘要依次连接两种代码、日期和因子、前收、收盘、状态的
  Python float.hex 表示，分隔符为竖线，使用 ASCII 字节的 SHA-256。核定版另核前序与恢复日的原码、映射与原行摘要。
- 核对实际挂牌身份、公司行动和逐值出处后，在审计包保留旧版与后续决定。历史审阅记录按 revision 递增。
  confirmed 或 withdrawn 需 decision 中的 reviewer、basis、approved_from。
  confirmed 还须提供含时区的 reviewed_at，核定可见日须晚于审阅当日。前序报价须在同一上市期。
  决策可见日起点取 available_from 与 approved_from 的较晚者。withdrawn 终止覆盖，旧版不再接替。
  不得按规则自动批准。原值被供应商修订、已自行恢复或代码映射变化时保留原值、返回 issues 待核。
- 按修订时点查询和按原构建复现要分别绑定补充摘要。不得跨证券、按日期范围外推、改写原始文件或由报警直接启动重算。
  [日更检查](../workflows/daily_update.md#复权异常)与 [人工独立回放](../workflows/financial_v4_acceptance.md#可选复权衔接)分开执行。取证读口在默认证券映射前读取物理代码。回放专用行情副本只供隔离计算，验收清单排除原始行情替换。

**旧上市主体没有恢复因子时的独立补充**

[旧上港集箱权益锚点](../../.resources/default_data/supplement/adjfactor/closed_listing.json)只适用于
`T600018.SH` 的旧上市期。供应商两个代码均未返回这段历史的非空因子。按 1 起步，2003-04-10
按送转与每股派现 0.40 元核对 9.99 元的除权参考价。2005-08-22 复牌不计算除权参考价，
原审阅版按每原股持有 1.22 股并获现金 1 元再投资。20270103 起撤销 20050822 理论锚点。保留 20030410 的 2.04004004，含后续沿用共 800 笔实存报价，末笔为 20060925。按同一上市期前填，不跨入 20061026 的新主体。

在独立审阅中显式使用 [ClosedListingBook](../../src/data/util/prices/closed_listing.py)。
现行版从北京审阅日 20270103 起使用。向 read 传入日期、审阅日 asof 与同一冻结快照的物理行读取器 reader，
默认使用 read_quotes。dates 仅返回首锚，coverage 返回 800 个核验键。20050727 及 20050822 仍为控制报价。显式指定旧版可重现 20270102 的两个锚点。整份文件摘要、前序、
末次报价和目标原行均受校验。出现 issues 时不得消费该批。此补充早于现有风险回放起点，
与要求供应商恢复日的 AdjfactorBook 分开绑定，常规行情、复权价和 v4 不自动加载。
服务器验收记录在 `results/custom/adjfactor_governance/20270101_second/accepted.json`。
000921 的 8 个交易日曾沿用原 B1，后续实发已替代。

**保存期末锚点的历史复权补充**

[历史复权补充](../../.resources/default_data/audit/adjfactor/20270102/equity_history.json)在 20270102 可见。20270103 起三案全部撤销，原报优先，旧审阅证据另存，独立 A4 也已由实发替代。以下为撤销前的计算口径。
重庆实业以 2008-12-05 的 1.138 为锚，按股改及先前权益回推 2,257 笔。中毅达以 2026-11-06 的
72.136 为锚，保留 2014 年股改和 2015 年追送，回推 6,255 笔。金浦钛业以 2020-01-02 的 4.5265
为锚，回推 1997-01-02 至 2019-12-31 共 4,772 笔，恢复上市日沿用 6.60 元开盘参考价的收益口径。
与 2021—2022 年 A4 的覆盖日期无交集。各案按固定值区间保存核定值，原报和原行摘要逐日取证，另保存锚点、权益日期、
前序报价日期和比率。比率只用于核验，禁止自动套用倍率。

以 `AdjfactorBook(path=...)` 显式绑定这份文件及其摘要，首笔原始报价允许是项目已有历史起点。
读取时逐笔核对目标原行和保留的锚点。服务器逐日验收目录为
`results/custom/adjfactor_governance/20270101_equity_history/` 和
`results/custom/adjfactor_governance/20270101_jinpu2020/`。后者记录合并后的历史补充摘要。
新手动代次拒绝在现行目录中保留已退役的早期股权簿。完整价格链仍从 19970102 初始化，另核对停牌价格延续及上市参考价。

Financial downloads that call `secid_adjust(..., drop_old=False)` retain the source symbol alongside the mapped security ID. Historical partitions can contain a numeric ID in both columns. The [financial snapshot reader](factor_engine.md) checks mapped Beijing aliases and reconciles disputed fields with consolidated statements visible at the cutoff. It leaves the vendor rows intact.

Financial accessors append reviewed JSON rows to the matching reporting-period slice in memory. Direct `DB.load()` and the source partitions retain their original rows. Point-in-time selection checks the announcement date first and uses the flag only to rank filings for the same security, period, and announcement date. Existing factor outputs require a separate replay to incorporate any changed inputs.

The [recovered Feather statements](../workflows/financial_pit_review.md#feather-历史披露补充) join PIT queries after the raw cache. They fill the interval before the first available filing, subject to a documented expiry. The v3 replay includes these statements in its worker input checks and starts a fresh ledger. Retain v2 receipts for historical comparison. Raw conflict evidence and source downloads stay separate from recovered statements.

```python
from src.data.loader import BS, IS, CF, INDI, FINA

# Common interface for BS/IS/CF/INDI
BS.acc(val, date, lastn=1)       # cumulative (YTD) values
IS.qtr(val, date, lastn=1)       # single-quarter values
CF.ttm(val, date, lastn=1)       # trailing-twelve-months
INDI.qoq(val, date, lastn=1)     # quarter-on-quarter growth
IS.yoy(val, date, lastn=1)       # year-on-year growth

# Latest (cross-sectional) variants
BS.acc_latest(val, date)         # → pd.Series indexed by secid
IS.qtr_latest(val, date)

# Expression-based evaluator
from src.data.loader import FinData
fin = FinData('is@revenue@ttm / bs@total_assets@acc')
series = fin.get_latest(date)      # → pd.Series
df     = fin.get_hist(date, lastn=4)  # → MultiIndex (secid, end_date) DataFrame
```

### `ANALYST` — `AnalystDataAccess` (`loader/analyst.py`)
```python
from src.data.loader import ANALYST

ANALYST.get_trailing_reports(date, n_month=3)   # trailing analyst reports
ANALYST.get_val_est(date, year, val)             # consensus estimate for a year
ANALYST.get_val_ftm(date, val)                   # forward-twelve-months estimate
ANALYST.target_price(date)                       # consensus target price
```

<a id="consensus-audit"></a>
#### 分析师一致预期审计

按截止日向前取 `30 × n_month` 自然日，含两端。机构、证券和季度内各字段取最后非缺失值，同日沿用输入顺序。按该组最新报告日计算 180 自然日半衰期，按指标剔除缺失预测及其权重，保留零和负值。无有效值或权重和为零时返回 NaN。

`get_val_est` 把收入、营业利润、利润总额、净利润从万元转为元一次。年度比率直接除以元市值。FTM 按滞后截止日的自然月 m 使用 `((12-m) × 本年 + m × 次年) / 12`，单年有效时全取该年，两年均缺时保留缺失。

在独立进程运行 `.venv/bin/python -B -m tests.data.consensus_diagnostics`，逐日核对 23 个预测及 4 个修订因子。详见[样本结果、数据来源与历史修复方案](../workflows/consensus_repair.md)。存量和新值混用会形成断点，审计命令只写新的诊断目录。

### `MKLINE` — `MinKLineAccess` (`loader/min_kline.py`)
```python
from src.data.loader import MKLINE

MKLINE.get_1min(date)            # → pl.DataFrame
MKLINE.get_5min(date)            # → pl.DataFrame
MKLINE.get_kline(date)           # 1min with fallback to 5min
MKLINE.get_inday_corr(date, val1, val2, lag1=0, lag2=0)
```

### `EXPO` — `ExposureAccess` (`loader/exposure.py`)
```python
from src.data.loader import EXPO

EXPO.get_risks(start, end, field)   # microstructure risk features
```

---

## 5. `DATAVENDOR` Facade (`loader/data_vendor.py`)

The primary entry point for cross-source computed data:

```python
from src.data.loader import DATAVENDOR

# Security universe
secid = DATAVENDOR.secid(date)

# DataBlock getters (lazy-loaded, cached internally)
blk = DATAVENDOR.get_quotes_block(dates)            # price-adjusted OHLCV
blk = DATAVENDOR.get_returns_block(start, end)      # close/vwap daily returns
blk = DATAVENDOR.get_risk_exp(dates)                # CNE5 factor exposures

# Forward return labels
blk = DATAVENDOR.nday_fut_ret(secid, date, nday=10, lag=2)

# Market cap and factor exposures
blk = DATAVENDOR.ffmv(secid, date)                  # float market cap
blk = DATAVENDOR.risk_style_exp(secid, date)        # CNE5 style exposures
blk = DATAVENDOR.risk_industry_exp(secid, date)     # CNE5 industry exposures

# Single-date quotes and returns
df  = DATAVENDOR.day_quote(date, price='close')     # (secid, price) DataFrame
df  = DATAVENDOR.get_quote_ret(date0, date1)        # single-period return
df  = DATAVENDOR.get_miscel_ret(df)                 # arbitrary (secid, start, end) returns

# Financial data
s = DATAVENDOR.get_fin_latest('is@revenue@ttm / bs@total_assets@acc', date)
df = DATAVENDOR.get_fin_hist(expr, date, lastn=4)
df = DATAVENDOR.get_fin_yoy(expr, date, lastn=4)
df = DATAVENDOR.get_fin_qoq(expr, date, lastn=4)
```

### Forward returns

`DATAVENDOR.nday_fut_ret` uses the Torch product of `1 + r` minus one for simple
daily close or VWAP returns, at trading offsets `lag` through `lag + nday - 1`.
With the default 10 and 2 the price endpoints are T+1 and T+11. A missing
daily return propagates. The last required session must have arrived, even
for a request shorter than the horizon. This change does not regenerate
training labels or change portfolio execution.

The daily block forward-fills adjusted quotes, unlike the adjacent-quote
query above. A carried halt contributes zero until resumption. The existing
fill can also extend past delisting or lack an anchor after a long gap.
Close may use the persisted IPO reference on the listing day. VWAP has no
such substitution. Check these cases separately when validating endpoints.

For historical statistics and reports follow the
[forward return cutover](factor_engine.md#forward-return-cutover).

All underlying singletons are accessible as class attributes:
`DATAVENDOR.TRADE`, `DATAVENDOR.RISK`, `DATAVENDOR.BS`, `DATAVENDOR.IS`,
`DATAVENDOR.CF`, `DATAVENDOR.INDI`, `DATAVENDOR.FINA`, `DATAVENDOR.ANALYST`,
`DATAVENDOR.MKLINE`, `DATAVENDOR.EXPO`, `DATAVENDOR.INFO`.

---

## 6. Loaders (`loader/loader.py`)

```python
from src.data.loader import BlockLoader, FrameLoader
from src.res.factor.loader import FactorLoader, FactorCategory1Loader

# Load a DB key as a DataBlock
blk = BlockLoader('trade', 'day', feature=['close','volume']).load(start, end)

# Load a DB key as a raw DataFrame
df  = FrameLoader('trade', 'day').load(start, end)

# Load named factors via FactorCalculator
blk = FactorLoader(['factor_A', 'factor_B']).load(start, end)

# Load all factors in a category1 group
blk = FactorCategory1Loader('quality').load(start, end)
```

---

## 7. PreProcessor System (`preprocess/`)

Preprocessors transform raw database blocks into normalised `DataBlock` tensors.

[DataBlock rebuilds](../../src/data/preprocess/nightly_rebuild.py) accept checkpoint
and progress callbacks through RebuildHooks. Factor repairs supply them on the
repair job and minute replay passes them directly. Without callbacks, checkpoints
still call the job guard so a nightly deadline can interrupt the rebuild safely.

### Auto-registration
Any class named `PrePro_<key>` is registered automatically by `PreProcessorMeta`.

### Processor discovery

`PreProcessorMeta` registers processor subclasses. Consult
`src/data/preprocess/processors/` for current keys and
[PreProcessorTask](../../src/api/pkgs/preprocess.py) for the update entry point.
The CLI, model loader, rollback and nightly maintenance supply
`factor_loader=FactorCategory1Loader` from `src.res.factor.loader.blocks`
when composing factor processors. The raw data registry has no research imports.

### Shared index features for MASTER

The [daily MASTER schedules](master.md) load `market63` on demand through `SpecialDataSet`. Three `index_daily` series supply one shared row per signal date. The loader requires 60 complete trading sessions, including that close. It skips dates with incomplete context and keeps the index row separate from the security grid. Baseline models use the regular `day` and `y` blocks. Both Qlib variants keep `y`. Alpha360 expands 67 adjusted `dayohlcv` rows into eight tokens during the forward pass. Alpha158 loads eight daily `exposure/alpha158` rows per security through a [file-backed index](../../src/data/preprocess/alpha158.py). Missing daily files fail the load before training. Both use the local `trade/day` source.

### Full Stock JEPA inputs

The [full Stock JEPA dataset](stock_jepa_full.md) combines the existing six-field `day` grid with CSI 300 closes from `index_daily`. The loader builds one shared market row per day before filtering the stock examples, keeps missing labels separate from price eligibility and expands 126-session windows on demand. Inference uses the calibration stored with the model.

### Registered processor keys
| Key | Description |
|-----|-------------|
| `y` | Return labels + cross-sectionally neutralised variants |
| `day` | Adjusted daily OHLC, VWAP and free-float turnover |
| `dayohlcv` | On demand, adjusted daily OHLC, VWAP and share volume for Alpha158 and Alpha360 |
| `15m`, `30m`, `60m` | Intraday bars normalised by daily preclose and turnover |
| `week` | 5-day rolling OHLCV reshaped into inday dimension |
| `style`, `indus` | CNE5 risk model factor exposures |
| `quality`, `growth`, `value`, `earning`, `surprise`, `coverage`, `forecast`, `adjustment` | Factor category groups |
| `hf_momentum`, `hf_volatility`, `hf_correlation`, `hf_liquidity` | High-frequency factor groups |
| `momentum`, `volatility`, `correlation`, `liquidity`, `holding`, `trading` | Further factor groups |
| `dfl2` | Dongfang L2 characteristics — rolling rank (**frozen**, `ENABLED=False`) |
| `dfl2cs` | Dongfang L2 characteristics — cross-sectional z-score (**frozen**, `ENABLED=False`) |
| `minc` | All selected `min_chars` columns — CS z-score, NaN→0 (`DateChunkYears=1`) |
| `mincr` | All selected `min_chars` columns — rolling pct_rank then CS z-score, NaN→0 (`DateChunkYears=1`) |

### Incremental update via `load_with_extension`
Processors load existing dumps and only compute new date spans, merging with an `EXTENSION_OVERLAY` overlap to avoid edge discontinuities. Set class attr ``DateChunkYears`` (e.g. `1`) to compute missing spans one calendar year at a time, then merge along date. ``DataBlock.merge`` currently uses 1-D broadcast indexers because ``INTERSECT_MESH_MAX_BYTES=-1``. Positive thresholds compare logical mesh volume, not physical storage: meshgrid may share storage, and advanced indexing must be profiled separately.

---

## 8. Model input loading

`ModuleData` and `ModuleDataConfig` live in `src/res/model/data/module_data.py`.
This boundary loads blocks for fit or prediction, aligns features and labels,
and manages input caches. Label references use the configured source and
feature. An omitted source refers to the default `y` source. See
[neural model configuration](nn_models.md) for the training-side callers.

## 数据质量治理

涨跌幅、复权收益、财务报表等核心数据既要有日常发现机制，也要集中排查存量。日常检查保留异常键、首次发现时间和复查结果，历史排查覆盖同类证券、日期及上下游。其他数据按影响和使用频率处理，默认不增加专项监测、全历史扫描或长期补充表。

财务数据沿用[财务 PIT 取证与回放机制](../workflows/financial_pit_review.md#取证与回放约束)。供应商事后补数可能改变历史可见版本和因子值。沿用缺期与冲突监测、披露取证、逐版补充和回放验收，不因供应商补回数据就覆盖历史或撤销补充。

以下流程适用于行情和复权数据。

1. **定位异常。** 对比复权收盘价计算的收益率与日表涨跌幅，统一单位，核对次日前收、停复牌、除权和换码。偏差用于筛查，不能直接推导复权因子。
2. **复查原供应商。** 先向 Tushare 等原来源按证券和区间限速查询，复用同机有效响应。比较原始行、最新返回和已有补充。接口失败或缺少权限时标记待查，不能判定供应商尚未修复。
3. **优先修原始数据。** 已修订的部分按证券、日期、字段定向回补。保留备份、原始响应与落盘回执。验证区间两端连续性、关联字段、派生量和范围外不变，评估受影响的下游窗口。多机修复各自下载并核验。
4. **控制补充范围。** 仅对供应商仍有错误或缺失且证据充分的部分补充，记录适用区间、依据及复查条件。计算可复现的派生量按明确公式维护。证据不足时留待核查。
5. **验收后撤销。** 在隔离环境移除对应覆盖，确认原始数据独立满足要求，核实前后边界和下游结果后撤销已解决部分。部分修复仅撤对应键，保留历史证据、旧版本和回退路径。冻结中的回放不换输入。

## 9. Data Download Layer

### Tushare (`download/tushare/`)
```python
from src.data.download import TushareDataDownloader

TushareDataDownloader.update()           # incremental update of all registered fetchers
TushareDataDownloader.rollback(date)     # rollback to a specific date
```
All existing Tushare offset downloads, including the nine financial endpoints,
use [TushareIterateFetcher](../../src/data/download/tushare/basic/fetcher.py).
Pages overlap by one row and advance by the actual result length. A separate
probe verifies the end. Repeated pages, unstable boundaries, malformed
schemas and wrong report periods fail the query. Resume caches include
the paging strategy and raw pages. Incompatible caches restart just that
query. Per-call page budgets count newly accepted pages. When a numeric field
has floating-point observations on some pages and only nulls on others,
pagination retains the floating dtype and preserves the missing rows.

[Financial downloads](../../src/data/download/tushare/basic/financial.py)
use complete vendor responses. For income, balance sheets and cash flow,
[version acquisition](../../src/data/download/tushare/basic/financial_versions.py)
reads the default consolidated slice and the pre-adjustment slice
(`report_type=5`). Retain all candidates earlier than the first default
filing for the same vendor ticker and period. Do not copy previous local
snapshots into the result. Missing previously verified original dates block
replacement and require review. Coverage changes are diagnostic.

In normal daily updates each of these three tables also queries `f_ann_date`
one calendar day at a time, independently of the rolling report periods.
The scan overlaps recent days, resumes from a machine-local
`financial_disclosures/<table>.json` cursor and commits at most seven days
per step. Reconcile changed rows with their complete report periods and
retry missing original versions for restatements during the overlap.
A mismatch or a concurrent publication keeps the affected step pending.
Indicators use the same daily cursor policy with `fina_indicator_vip(ann_date=...)`.
Each changed disclosure triggers a complete report-period download and an exact
comparison with the announcement response, including ties. Save the historical
differences and event dates to `financial_disclosures/pending/indicator` for
review. The announcement scan advances after durable acquisition. It cannot
publish silent changes or replace inputs used by earlier replay receipts.
Indicators have no type 5 slice. The regular rolling and explicit period
downloads remain live writers. Before replacing any of the four partitions,
save removed and added rows under the machine's
`financial_disclosures/versions/<table>` directory. Keep evidence separate
from live PIT inputs. A vendor that has already withdrawn an earlier version
may require independent disclosure evidence.

The [candidate check](../../src/data/download/tushare/basic/financial_candidates.py)
compares highest-priority rows by downloaded security ID and actual disclosure
date within each period. Loader-only issuer aliases and supplements apply later.
Each dated JSON observation describes new, changed and disappearing ties,
including nulls alongside values, differing amounts, reassigned profit pairs,
vendor code or report type changes and exact duplicates. For EBIT, EBITDA,
ROIC, invested capital, cash ratio and inventories, flag replacement of a
number by a blank within a filing without assuming a withdrawal. The batch directory
keeps `before.feather` and `after.feather` for nonempty deltas. For affected
disclosures it also keeps the complete top-priority groups, including unchanged
peers, in `candidates_before.feather` and `candidates_after.feather` when present.
Initial ties also produce evidence. A new or changed conflict triggers a
grouped warning. A disappeared tie still needs review. These receipts describe
downloads and do not verify publication, PIT selection or downstream replay.

After the event scan each of the four tables checks one historical quarter
per cutoff against the complete vendor response. Rotate by oldest attempt,
starting with recent mature quarters. Include stored quarters from 1997Q1
and gaps from 2005Q2 through cutoff minus 120 calendar days.
`financial_disclosures/audit/<table>.json` records each period's last attempt
and result. Differences include the before/after row counts, schema and
row changes in a separate receipt directory. Identical deltas share Feather
files and each observation has a dated JSON receipt. A silent change requires review
before publication. A failed check warns independently of the daily cursor.
A bounded manual overwrite only refreshes its selected periods.
Malformed or unexpectedly empty responses never displace a stored partition.
The writer checks for a concurrent daily publication before replacement.

Coverage counts distinct securities. Raw cash-flow `free_cashflow`,
indicator `fcff` and `fcfe` availability and the
number of securities with any `update_flag=1` are vendor statistics. A drop
of more than 10% from the previous count for that period still warns. Required
fields, including the presence of a numeric version flag, also warn below
10% coverage for samples of at least 100 securities. After core downloads,
the daily log reports computed FCF, FCFF and FCFE for the two latest quarter
ends at the update cutoff. Each denominator is the union of visible
general-enterprise consolidated cash flow and income filings for that period.
The same minimum coverage threshold applies to these computed fields.

For the audited 2002–2024 main-business annuals exceeding offset 100000,
fetch P/D/I/S separately and verify the accessible unfiltered rows including
multiplicities. An unknown overflow or overflowing slice raises
`TushareOffsetError` with its filters and cursor. Never treat the ceiling as EOF.
See the [maintenance runbook](../../configs/automation/README.md#continuous-data-maintenance).

Fetcher tasks live in `download/tushare/task/t*.py` and are discovered dynamically via `TushareFetcher.load_tasks()`.

### Sell-side SQL (`download/sellside/from_sql.py`)
```python
from src.data.download import SellsideSQLDownloader

SellsideSQLDownloader.update()   # update all factor_settings entries
```
Downloads factor data from multiple sell-side SQL servers in 60-day chunks.
An incremental update summarizes active feeds with a lag of more than three
trading sessions in one warning. It uses the latest valid cross-section at or
before the sellside cutoff in `valid_values`. Missing or unreadable statistics
are identified separately in that message. A lag warning leaves the portfolio
alpha age limit at one calendar month.

### JinMeng HFM terminal (`update/hfm/`)

The HFM terminal exports risk-model and longcl files to `DB_models`. The server
imports regular files and directories under that database in each updater archive.
If an old transfer also contains retired data, the importer logs how many entries
it skipped and retains the original archive with a `.retired-` prefix.

```python
from src.data.update.hfm import JSDataUpdater

JSDataUpdater.update()
```

---

<a id="10-custom-update-layer-updatecustom"></a>

## 10. Custom Update Layer

```python
from src.api.pkgs.custom import CustomDataUpdater

CustomDataUpdater.update()    # runs all registered BasicCustomUpdater subclasses
```

The [Custom dispatcher](../../src/api/pkgs/custom.py) discovers producers from both domains. The [daily plan](../../src/api/pkgs/data_schedule.py) inserts the
sellside download between Custom stages. Calling `CustomDataUpdater.update()`
directly runs every registered calculation including CNE5 and assumes external
inputs are already available. To run CNE5 alone, use
`CustomDataUpdater.selective_update(['risk.cne5'])`. The legacy key and
`custom.CNE5Updater` resolve to the same job and run once if selected together.
The direct `RiskModelUpdater` API and the scheduled job use the same
[calculator](../../src/res/risk/cne5.py) with separate exposure and risk windows.
Reading published exposures through `RISK` requires neither updater discovery nor a calculation.

<a id="register-custom-updater"></a>

### Register a Custom updater

Put one ordinary Python module under [data/transform](../../src/data/transform/) for
market facts or [res/derived](../../src/res/derived/) for research outputs. Nested
modules are supported. The [base class](../../src/data/update/basic.py) registers
subclasses automatically. No menu edits or package imports are needed. Prefix
helper filenames with `_` to exclude them from discovery. Restart the Python
process after adding modules. Move existing local modules from `data/update/custom` into one of the two discovery roots and update the base class import.

```python
"""Example of a research task that follows the risk stage."""
from __future__ import annotations

from src.data.update.basic import BasicCustomUpdater
from src.data.update.schedule import UpdateStage
from src.proj import Base

__all__ = ['ExampleUpdater']


class ExampleUpdater(BasicCustomUpdater):
    UPDATE_STAGE = UpdateStage.AFTER_RISK
    DEPENDS_ON = ('CNE5Updater',)

    @classmethod
    def proceed_update(cls, start=None, end=None, overwrite=False, **kwargs):
        cls.logger.info(f'Checking {start} through {end}, overwrite={overwrite}')
        # Publish validated outputs with DB.save and return SUCCESS when changed.
        return Base.UpdateFlag.SKIPPED
```

Use a globally unique class name. This example appears as `custom.ExampleUpdater`.
The dispatcher preserves verbosity and indentation. Use `cls.logger` for
task-specific progress. The base logs the result for incremental and forced
updates. Forced selection preserves the chosen range and passes `overwrite=True`.
Declare supported rollback and recalculation modes separately on the class.

Declare [`UPDATE_STAGE`](../../src/data/update/schedule.py) on each Custom class that
needs to run earlier than the default. Use `AFTER_CORE` for core-only inputs such
as ST, `AFTER_SELLSIDE` for work between sellside and risk, and `AFTER_RISK`
for labels and other default tasks. Reserve `SELLSIDE` for the download.
`RISK` runs under the independent risk switch. Use `DEPENDS_ON` for prerequisite
Custom class names. CNE5 follows ST and precedes residual labels. Daily minute
features precede rolling features, which feed minute tags. These are ordering
constraints for selected tasks. Unselected prerequisites are never run implicitly.
Within a stage, the lowest `UPDATE_ORDER` among ready items runs first. Class names break remaining ties independently of import order.
Missing dependencies, cycles, invalid stages and dependencies on later stages
fail validation before work starts. Selection and switches still restrict writes.

The market microstructure [risk functions](../../src/res/risk/market_daily.py)
are shared by FactorSeq audits and the daily producer. Importing the calculations
does not register any updates.

### Registered updaters

| Updater | Output DB |
|---------|-----------|
| [CNE5Updater](../../src/res/derived/cne5.py) | `models/tushare_cne5_{exp,coef,res,cov,spec}` |
| `AdjPriceUpdater`, `ListingPriceUpdater` | Adjusted prices and listing reference prices |
| `MinCharsDailyUpdater`, `MinCharsRollUpdater`, `MinCharsTaggedUpdater` | `min_chars/min_chars`, `min_chars_roll`, `min_chars_tag` |
| `ClassicLabelsUpdater` | `labels/ret5`, `ret10`, `ret20`, `ret5_lag`, ... |
| `DailyRiskUpdater` | `exposure/daily_risk` |
| [Alpha158Updater](../../src/res/derived/alpha158.py) | `exposure/alpha158` with 158 raw features per eligible stock |
| `MultiKlineUpdater` | `trade/5day`, `10day`, `20day` |
| `CustomIndexUpdater` | `index_daily_custom/<index_name>` |
| `MarketDailyRiskUpdater` | `market_daily/risk` |
| `WeekRankLoserUpdater` | `exposure/week_rank_loser` |
| [STUpdater](../../src/data/transform/st.py) | `exposure/st` by trading date, with `date, secid, st, st_days` |

The incremental `custom.STUpdater` fills missing ST partitions for available
`trade/day` dates within the last 20 trading sessions and the configured update
window. This limit also applies on first deployment. An explicit maintenance
range passed to `STUpdater.proceed_update` can start in 2005. A forced menu
range rewrites its dates within the configured window. After correcting the name history, include the remaining affected run through its end when rebuilding. During a rollback, existing ST partitions inside the rollback window follow the restored reference data.

Read a session with `DB.load('exposure', 'st', date)`. Each listed SSE, SZSE or BSE security has one row. Use the effective name in `information/change_name` from the later of its start and announcement dates through its inclusive end. ST and *ST names, including historical S and G prefixes, count from one on the first confirmed exchange session. Weekends do not add days. Suspension does not stop the exchange calendar. Consecutive ST renames continue the count, normal sessions have zero, and unavailable names leave both fields null. A gap breaks the confirmed run. Partial builds read the earlier history before the requested start. Today's security name is never projected backward.

This table serves [optional fit filtering](../workflows/training_run.md#fit-st-filter). Universe, MicroCap_400 and CNE5 use `INFO.get_data_exclusions` for effective ST and independent risk events including advance notices. Unknown names are excluded from eligibility while their ST fields remain null. Portfolio callers retain the existing `INFO.get_st` rule. The [historical repair](../workflows/st_repair_plan.md) runs before financial v4 and verifies the frozen ST inputs for its risk stage.

The continuous maintenance job `alpha158_backfill` builds the first history from 20100101 on each server. See the [MASTER backfill guide](master.md#alpha158-日更与首次回补) for the standalone script, parallel batches, overwrite bounds after corrections and temporary disk usage.

---

## 11. Data Flow

```
External Sources
    ├── Tushare API         ─→ download/tushare/  ─→ trade, financial, ...
    ├── Sell-side SQL       ─→ download/sellside/ ─→ sellside/
    ├── JinMeng terminal    ─→ update/hfm/        ─→ models/
    ├── BaoStock/RiceQuant  ─→ download/other_source/ → trade/
    └── Web crawlers        ─→ crawler/           ─→ announcement/

Raw DB
    └── DateDataAccess singletons (TRADE, BS, IS, CF, INDI, FINA, RISK, ANALYST, MKLINE, EXPO, INFO)
            └── DataBlock.load_raw() / DB.loads()

Custom Derived Data
    ├── CustomDataUpdater → labels, exposure/, index_daily_custom/
    └── PreProcessor (PrePro_*) → block dumps (.mmap) + norm files (.pt)

Model Inputs
    └── ModuleData.load()
            ├── Prepared or explicitly configured input blocks
            └── DataCache (disk)                         → cached aligned blocks
```

---

## 12. Common Patterns & Gotchas

### Point-in-Time (PIT) Queries
`get_specific_data(start, end, data_type, field, prev=True)` loads data from the *previous* trading day and relabels it to the query date. This is the standard way to avoid look-ahead bias.

### Alignment Convention
`DataBlock.blocks_align(blocks)` uses:
- **secid**: intersection across all blocks
- **date**: union, trimmed to the latest `min(date)` across blocks

This means adding a short-history block will trim dates from all other blocks. Be careful when mixing `minc`/`mincr` (minute history from 2010) or leftover `dfl2` dumps with `day` (full history).

### Polars vs pandas
- `MKLINE` always returns `pl.DataFrame`.
- `DFCollection` is pandas; `PLDFCollection` is Polars.
- `DataBlock.from_polars(df)` is the Polars construction path.

### Survivorship Bias
`INFO.mask_list_dt(df)` and `DataBlock.mask_values({'list_dt': 91})` blank out observations before listing + 91 days. Always apply to return labels.

### Forward-fill policy
`DataBlock.blocks_ffill(blocks, fillna='guess')` forward-fills factor blocks (non-OHLCV, non-y) by default. Return blocks (`y`) and intraday blocks are not filled.

### `FREQUENT_DBS` caching
The date-incremental raw mmap cache applies to `trade.day` and `trade.day_val`. Reads of 500+ dates normally reuse the dump and fetch missing dates. Explicit daily factor requests bypass it. A full daily quote request also bypasses a cached block containing `adjfactor`. The dump keeps all source columns. The `raw_sources_only()` context bypasses raw dumps.

`models.tushare_cne5_exp` stays in `FREQUENT_DBS` for rollback cleanup. Normal reads bypass its historical raw dump and use DB security mapping once. An in-memory extension rechecks overlapping source files and reloads the block when a partition changes. Old raw files can remain on disk. Existing fit and predict blocks need a separate rebuild.

### CNE5 industry and historical replay

SW industry membership uses inclusive `in_date` and `out_date`. An undated lookup returns open intervals. Downloads require both current and historical records, valid L2 mappings and no conflicting active industries or lost intervals. A missing or ambiguous industry remains an all-zero vector. WLS requires previous-session estimation eligibility, a positive weight, one industry and positive volume on the return date. Residuals cover the entire previous exposure roster. See [full replay acceptance](../workflows/financial_v4_acceptance.md#cne5-full).


## Ownership and price publication (2026-11)

- Shared adjusted/listing price calculations and publication: `src/data/util/prices/`.
- DailyQuote publishes validated `trade/day` first, then builds adjusted prices under the same cross-process price lock. Download does not import custom updater classes.
- Day publication reports create/replace/skip explicitly. An unchanged response may still repair missing adjusted prices, but it does not count as newly downloaded raw data; an empty updated-date set reports `SKIPPED`.
- Only the first trading date on/after the fixed `START_DATE=19970101` may omit a previous adjusted-price panel. A missing predecessor triggers iterative backward discovery followed by chronological construction. A gap in raw trading-day data fails explicitly; a per-run start date never creates a new seed boundary.
- `AdjPriceUpdater` checks source/output receipts and skips unchanged files. Ordinary price reads use the existing panel. If a live endpoint lacks a held price, the reader reloads the adjusted panel from disk when the file exists. Frozen snapshots read their own panel. Holdings still missing an endpoint keep their weight with zero return. Source revisions propagate forward through stored adjusted-price dates when the raw day is published.
- `ListingPriceUpdater` is registered, follows AdjPriceUpdater, and refreshes changed listing-day sources. It owns the full `information/list_day_price` table.
- Custom updater dependencies are validated before execution. Full and selective updates both use dependency order, with `UPDATE_ORDER` breaking ties among ready tasks; selection still limits which updaters run.
- Derived `.source.json` receipts record input/output file size and nanosecond modification time, not content hashes. They are internal invalidation metadata, not immutable research provenance. Missing receipts require verification/reconstruction; database schemas remain unchanged.
- Cross-domain repairs live under `src/ops/maintenance_jobs/`, including `sec_minute_downstream.py` and `repair_microcap.py`. Data maintenance and rollback journals: `src/data/maintenance/`; quality date statistics: `src/data/quality/`. Reading quality metadata never builds it; run a sellside update or explicit backfill first.
- [Standard FactorSeq](../../configs/experience/model/factor_sequence/STANDARD_MIGRATION.md) uses registered daily stock and performance processors. The stock block preserves causal observation ages across shards. Performance and market blocks each store a single shared row per session. All three bypass automatic filling and historical normalization.
- Factor-sequence preprocessing retains schema, transforms, bundles and processors. Experiment orchestration/source discovery is under `src/res/model/experiment/factor_sequence`; model diagnostics under `src/res/model/analytic/factor_sequence`; repairs under `src/ops/maintenance_jobs/factor_sequence_repair`.
- `preprocess/factor_sequence/repaired_bundle.py` owns streaming construction and legacy repair-manifest validation. The research source adapter passes explicit factor sources and readers; loading a bundle never imports maintenance or research registration modules.
- An existing predecessor file is the reconstruction boundary. Batch custom checks verify requested dates in order under one lock. Invalid replacement sources leave existing derived files intact.
- Snapshot reads bypass the live adjusted-price cache. Explicit validation reports incomplete frozen panels, and forced publication is rejected inside a snapshot.
- Resource headroom and RSS measurements live in `src/shared/resource/memory.py`. Data allocation policy lives in `src/data/util/memory_guard.py`, and tensor/DataBlock probes live in `src/data/util/mem_trace.py`.
- Software tests live under root `tests/`; callback `test` remains the production model evaluation stage.

Migration requires a coordinated source/entrypoint upgrade; old Python scheduling and factor-sequence command paths are not forwarding aliases. Do not migrate historical manifests, run IDs, ledgers or output directories. Existing manifests retain their recorded hashes; newly built datasets record current code using explicit logical component paths.
