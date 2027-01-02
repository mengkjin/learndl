# 历史质量治理的重算依赖与覆盖核对

本附录以 master `db6b6acc` 的调用和读写关系为底稿，并另列本轮手动候选的增补。该提交的实现范围与运行中 `2695b0d9` 的财务 v4 不同。后续变更需用最终冻结提交重新生成计划并验收。本页的「必须」指相应历史产物若要作为新基线继续使用，需在获准后的隔离候选中完成。没有对本轮正式重算的授权。

设 T 为九表财务、交易日历、行情、估值、证券映射、上市和事件源等可以共同证明完整的最后交易日。A 为批准并生效、通过物理原行和恢复行核验的修订日集合，H 为 A 与此前已发布但尚未重建共用下游的日期并集，D 为 H 中任一受影响日。详见[行情证据](history_price_evidence.md)。日期加减均按交易日，另注明自然日的除外。历史原值日期取 **已有日、因子应发布日、实际下游消费日** 的并集，按因子的生效和停更边界裁剪。既有中间缺口、首尾未发布、上游缺源和合法未成熟分别记账。

## 1. 前置关系与输出

| 分类 | 生产者与范围 | 必读输入、写出和验收 |
|---|---|---|
| 必须重算 | [行情影子与衔接](../../src/ops/maintenance_jobs/financial_adjustments.py) | 底层 `trade/day`、`day_val` 及原始 ID 不回写。先核验已定向重取的[北交所双表基线](history_bse_sources.md)，对 A 逐行校验，在覆盖层合并核准的复权字段。更新 `information/list_day_price`，本轮完整历史从 19970102 首个交易日以空前序开始，逐日重算 `trade/adjprice` 至 T。按证券验证首日、停牌、复牌和除权边界，前填可能跨越修订日后的多个分区。交易影子排除在切换清单外。 |
| 必须重算 | [多日行情](../../src/data/transform/multi_kline.py)，2005 起 | 读 `day`，5/10/20 日分别重算已有各分区与 D 至 D+n−1 的并集。旧跨证券填充问题可影响 H 之外的历史。按证券和日期核开高低收、量、价格因子及缺失。 |
| 必须重算 | [Alpha158](../../src/res/derived/alpha158.py)，2010 起 | 直接读 `day` 及因子，经 `PrePro_dayohlcv`，不从多日行情表拼接。每个变更日影响 D 至 D+60 的已有 `exposure/alpha158`。验证完整 61 日输入、158 列顺序、float32、允许缺失的相关性类字段。缺分区时华泰面板可以现场算，独立 Alpha158 的训练读取会报错，需另列该消费者的全区间缺口。 |
| 仅需验证 | [ST 历史](st_repair_plan.md)、上市边界、映射和预警 | ST 既有服务器修复先核回执与指纹。预警另读沪深北 90 自然日公告及 `warns_st_and_delist_90`。只有源修订、漏日或指纹不一致才重建对应区间。历史可见性、换码、上市前及退市日分开查，禁止未来行业回填。 |
| 必须重算 | [周排名](../../src/res/derived/week_rank_loser.py)与[股票池](../../src/res/universe/universe.py)，2010 起的受影响日 | `DATAVENDOR.get_returns_block(20070101,date)` 来自 `day` 复权后前填，上市首日用 `list_day_price`。重算 `exposure/week_rank_loser`，再重建受影响的 `universe/*` 排除列及 [UniverseSnapshots](../../src/res/universe/snapshots.py)。按日核对证券、首末 5% 比例、有效周数、loser 标志和筛选前后成员。不能只更新快照清单。 |
| 必须重算 | [MicroCap_400](../../src/res/derived/custom_index.py)，2005 起已有指数日期 | `day_val` 的自由股本乘收盘价、上市与 ST 决定沪深候选及持仓，组合收益读复权价。保留首日前持仓、信号和收益时点，核对成分及等权、`index_daily_custom/microcap_400` 百分数。该选股逻辑不使用 loser。 |
| 必须重算两日 | [日内风险](../../src/res/derived/daily_risk.py)、[市场聚合](../../src/res/risk/market_daily.py)，2010 起且须有分钟源 | `trade/day` 未复权字段、日估值、资金流、5 分钟等生成 `exposure/daily_risk`、`market_daily/risk`。仅改复权乘数不会直接改变原始日内量价。核对 8 维指标、来源覆盖和缺失。本次重建 20211115、1116，再传播到 UMR 和市场块。 |
| 仅需验证 | [市场事件](../../src/res/factor/defs/market/level0/market/event.py)，2011 起 | `000985.CSI`、中信一级指数、发布日期等生成 `market_factor` 的 `high_level_switch`、`selloff_rebound`、`platform_breakout`。核对预热、事件确认、起止和缺失。高位切换须从指数发布起有 244 个交易日，ATR 用 60 日。源缺失时事件未知。若变动先走[独立市场修复](../../src/ops/maintenance_jobs/citic_industry.py)，再算权重、合成和市场上下文。 |

**周排名的传播边界。** [收益块](../../src/data/loader/data_vendor.py)会在实际成交恢复前延续调整后价格，因此先找出每只股票实际日收益变化日 r。该日会进入截至 r 至 r+4 的五日收益。每个周收益端点向后以五日为步长取 50 周排名和 100 周有效性，最晚到 r+499。因截面排名影响其他证券，应整日比对和重建。无可靠 r 清单时从最早影响日至 T 保守核验。股票池默认排除项含 loser，旧分区已有同名列时普通读取不更新该列。须在候选路径显式重建、清理进程内旧快照再比对。上述提交遗漏了该链。本轮[手动候选](../../src/ops/maintenance_jobs/financial_price_dependents.py)盘点冻结根中从最早变更日到 T 的已有排名及股票池分区，并为只有股票池的日期补排名，保留当日完整证券集合和前填历史，仅裁剪排名运算到必要的 500 日。逐日登记发布，更新股票池时只重写 loser，保留物理证券号、成员和其他排除项。对股票池要求 date 与分区一致且换码后证券唯一。表头和实测结果见第 4 节。[回滚工具](../../src/ops/rollback/affiliated.py)有逐日恢复实现，但不应对生产路径直接调用。另核对现有 all/top 与基准成分路径，准备快照只支持 all/top。单独补股本和市值时还要向下追查 top 排序、微盘指数、FF3、全部市值估值比率、市值加权收益和 CNE5。

## 2. 因子原值、风险与标签

[主回放分组](../../src/ops/maintenance_jobs/financial_replay.py)由 `_full_groups`、`_full_inventory` 及[行情依赖](../../src/ops/maintenance_jobs/financial_returns.py)共同确定。按上述提交的 adjusted 分支静态展开，values 233 项、components 24 项、composite 1 项、residuals 13 项，共 271 项。这是注册名数，不能当作实际完成数。原逻辑只在已有区间内补有交易估值源的中间缺口，尚未发布、头尾缺口、停更范围和被下游额外消费的日期须独立核对。

| 分类 | 层级和顺序 | 影响范围、窗口和验收 |
|---|---|---|
| 必须重算 | 财务与基础 values | 从各自 init_date 到 T，按披露可见日、接替日及各期滚动窗确定影响。冻结四主表和五辅助表版本、六期 indicator、同日冲突裁定及公式账本。按[财务验收](financial_v4_acceptance.md)逐值复核质量、盈利、增长、估值、FCFE、公告及业绩惊喜。新版本、迟到更正与后续合法重述并列核查。 |
| 必须重算 | [一致预期](consensus_repair.md) | 20110104 起 22 项，年度估值、FTM、3/6 月变化、1/2 年增长率及 EPG，预热最长 540 自然日。当前年、滞后跨年、4/5 月切换和真实零值分别检查。原分组仅含四个预测增长率与 EPG。新候选须用扩充后的逐日计划和独立底层分区验收补齐 17 项，缺历史比对基线先停查。公式单项用目标价和 4 个修订因子作对照，目标价另受两日收盘修订影响，公告过滤的修订仍受 PIT 输入变动影响。 |
| 必须重算 | 市场收益敏感的股票原值 | 2011 起，5 项 beta、4 项原始 UMR、`mom_ltampl_v2` 与两项成交量切片合计 12 项。前一日流通市值与当日有效收益同集，核对零权重、缺端点及横截面。beta 1/2/3/6/12 月，UMR 1/3/6/12 月并预读风险均值窗口 10 日，振幅 160 日，切片 20 日。 |
| 必须重算 | 行情影子完成后 components → composite | 2011 起已有 21 项 PRICE_FACTORS，包括公告高价、8 项 PEAD、5 项量价相关、最高价距离、ATR、价量权重、资金流、日内和隔夜动量。公告高价查 365 自然日，PEAD 查 180 自然日并用事件行情，相关最长 12 月。核对除权与公告重合日。三个估值增强先用基础值、三年排名及稳定性，再合成 `valuation_augment`。 |
| 必须重算 | [北交所新增 97 个因子](history_bse_dependents.md) | components 按 20211115～20221222 内各自窗口核实原值及证券集。四个原始 UMR 另从 values 移至 components，保留全段。 |
| 仅需验证 | 其余不直接读取上述修复字段的原值 | 逐一核对[旧公式任务](../../src/ops/nightly_factor_repair.py)的日内 21 项和 DTOP 账本。普通收盘动量取 `pctchange/100`。FF3 独立读取收益、前日流通市值与 PB，未直接调用新市场收益函数。本次已覆盖两日量价及估值变更，其他变动需追加窗口。已挂起统计和块不证明原值正确。 |
| 必须重算 | [CNE5](../../src/res/risk/cne5.py)，2005 首个交易日至 T | 读取冻结 ST、行业、上市、财务、`day` 与 `day_val`。种子需预读 525 日日行情和 253 日估值。先用前日暴露和当日成交、涨跌幅生成 `coef/res`，再生成当日 `exp`。估计池 63 日，beta 252 日，动量前 525 日取前 504 日，残差波动依赖前 252 日，流动性 21/63/252 日。回归只纳入符合资格、成交量正、行业唯一、权重正的证券，残差保留上日暴露全集。不得把修订后的复权端点差直接代替回归使用的 `pctchange/100`。 |
| 必须重算 | CNE5 风险、附属风险因子 | `models/tushare_cne5_cov` 和 `spec` 按 504 日窗口，少于 126 日保留预热语义。联合 `exp/coef/res` 验证五类分区逐日齐备、因子轴、协方差对称性、特异风险有限性与预热掩码。风险附属因子直接读模型表，另验 size、beta、行业和风格在所有读口一致。 |
| 必须重算 | [原始标签](../../src/res/derived/labels.py)，2005 起 | 13 组。收盘 5/10/20 日各 lag0、lag1 共六组含残差。3 日 lag1 含收盘、开盘及 VWAP。开盘和 VWAP 各 5/10/20 日从 T+1 时点起算。对应标签日最晚为截止日减 horizon 再减 lag。端点用 `TRADE.period_return`，核对停牌价、换码、未成熟不发布和实际证券集合。 |
| 必须重算 | 风险完成后的 11 个股票因子 | 2011 起，`mom_aog/mom_aaa` 在公告后 1/3 个交易日完整时取残差，`exret_std` 为 1/2/3/6/12 月。四个 `umr_new` 用 1/3/6/12 月超额收益、披露事件、微观风险及 CNE5 行业和规模，风险窗额外读取至 20 日。核对公告尚未成熟时的缺失、变更后的横截面中性化。 |
| 必须重算 | [事件动量权重和合成](../../src/res/factor/defs/pooling/level0/weighted/event_momentum.py) | 生产版从 20170101 起，测试版从 20241201 起，遵守各自停更边界，检查所有已有权重与日期。以事件开始前一日因子及已确认区间收益重算分组评分。向前预读 35 日，权重窗口 10 日、半衰 5 日，裁剪非正值、全子因子归一、前填至多 20 日。核对 `pooling_weight` 与每日合成的 `secid`、权重和及全零回退。 |

### 残差持有期需要单独核定

`calc_classic_labels` 的六组残差标签取 `RISK.get_exret(d0,d1).sum()`。当前实现含两端，5 日期限实际取 6 行，[回放](../../src/ops/maintenance_jobs/financial_replay.py)也检查 `days+1`。CNE5 的 d0 残差对应前一交易日至 d0，端点价格收益从 d0 起算。需核定是否有意包含期初日，以及全缺失透视丢列、部分缺失跳过是否符合标签定义。此项与已修的前瞻收益复利问题分开。[现有测试](../../tests/automation/test_financial_replay.py)中 `test_residual_label_window_and_unchanged_close_returns` 锁定 20250822 信号的 20250825 至 20250901 六个 1% 残差加总为 6%，收盘收益仍为 5%。这是已实现的兼容口径，无法据此证明经济定义。现行默认仍用旧定义，新代次显式选择。见[六组残差标签实测](history_residual_audit.md)。

本机只读对 5 日 lag1 比较现公式和去掉首日的加总，以绝对差大于 1e−10 计。证券数为风险面板列数，尚未与端点收益取交集。该比较用于判断定义敏感性，不为旧残差数值背书。

| 信号日 | d0 至 d1 | 面板列数 | 变化列数 | 绝对差中位数（基点） |
|---|---|---:|---:|---:|
| 20110104 | 20110105 至 20110112 | 2,020 | 2,009 | 105.98 |
| 20181203 | 20181204 至 20181211 | 3,558 | 3,556 | 89.01 |
| 20240430 | 20240506 至 20240513 | 5,359 | 5,356 | 122.79 |
| 20250411 | 20250414 至 20250421 | 5,399 | 5,396 | 98.06 |

如调整，先统一日更、回放、验收、标签版本、模型跳过期与边界测试，再冻结。若保留原定义，须标明其与价格端点的观测差异。

## 3. 统计、数据块及模型

| 分类 | 范围与实际入口 | 依赖及验收 |
|---|---|---|
| 必须重算 | [已有日、周统计](../../src/ops/maintenance_jobs/financial_returns.py)，最早已有统计或新因子计划日至 T−1、T−5 | `factor_stats_daily/weekly` 的业务日期并入新因子计划和旧公式待办，原表仅供取日期。还原对应日因子、未来简单日收益复利和行业 IC。分批从空表开始，检查日期、行数、覆盖、分组、收益和 `simple-compound-v2`。若统计日缺对应原值，须先补原值或立案。统计重建不能修复旧因子本身。 |
| 必须重算 | [华泰 MASTER 面板](../../src/data/preprocess/ht_master/panels.py)，2010 起 | [六表](../../src/shared/numeric/ht_master.py)均按当日 CNE5 行业与规模做截面清洗。htpv1/5/20 用复权价、前收基准与调整量，hta158 优先读既有 Alpha158 并对缺股用 61 日行情现场算，htf64 另含财务、研报、技术输入，htmf93 用资金流、日估值、日行情与分钟数据。行情最多读 480 日，研报回看 450 自然日。冻结前逐表核实已有日、缺口及写入方，验 float32、证券集、掩码与中性化。见[补缺交接方案](history_governance.md#财务复权与前瞻收益合并方案)。 |
| 必须重算 | [风险块](../../src/data/preprocess/processors/risk.py) | `fit/style, indus` 从 20070101 至 T，predict 从 T−100 至 T。按月直接读模型分区，比对上市掩码、证券轴、特征顺序和数值。进程重启或清理旧 DataBlock，避免旧 raw 直接命中。 |
| 必须重算 | [标签块](../../src/data/preprocess/processors/labels.py) | `fit/predict` 既有 `y, y_lag0, y_open, y_vwap, y_raw5` 逐日期重建。前四类另读 CNE5 规模和行业，验证中性化、排名、缩尾及末端掩码。`y_raw5` 只取滞后五日原收益。现有准入强制 y 和 y_lag0，其他不存在的块不会自动创建。有明确消费请求才另列创建计划。 |
| 必须重算 | [行情块](../../src/data/preprocess/processors/trade.py)及[市场块](../../src/data/preprocess/processors/market.py) | 既有 `day/dayohlcv/week` 读 `day`，week 由 5 日窗口及首栏前收构造，不读 `trade/5day`。`dayohlcv` 默认按需读取。`market` 合并沪深 300、中证 500/1000 和微盘收益以及 8 维日风险的 120 日滚动标准化，最少 60 个样本。验首尾、月分片首日、停牌和缺失。 |
| 必须重算 | [因子类块](../../src/data/preprocess/core.py) | 对应变更因子全部已有 fit/predict 日期，查 `quality, growth, value, earning, surprise, coverage, forecast, adjustment, momentum, volatility, correlation, liquidity` 等实际类目。按字段加载原值再去缺失、缩尾、标准化，核特征名及位置、上市掩码和整日缺失。类块存在不代表已经包含所有因子。恢复单个历史日期时也须重建其整截面。 |
| 必须重算 | [历史归一化](../../src/data/preprocess/hist_norm.py)，仅限训练统计期受影响的键 | 默认训练历史 20070101～20161231，day 按五日间隔取 60 日窗、末值归一。核对 `PreProHistNorm.norm_path` 的 avg/std。若来源变动，在候选上用 `calculate(..., persist=False)` 复算并登记差异及正式发布目标。[夜间块重建](../../src/data/preprocess/nightly_rebuild.py) 的 norm_key 仅含 5 个分钟键，原流程漏掉 day/week 文件。本轮手动候选在对应 fit 块发布后校验日期轴，按现有 HistNormTasks 生成 day/week，逐一临时写出、读回比对、登记并核对发布回执。week 在 HistNormTasks 中，`has_histnorm('week')` 为假，另核实际消费。 |
| 必须重算 | [FactorSeq 和 FactorPerf](../../src/data/preprocess/factor_sequence/daily.py)，fit 自 2011 至 T，predict 从 T−119 至 T | [33 项输入](../../src/data/preprocess/factor_sequence/schema.py)每日需要 31 个 `stock_factor` 文件及一个 CNE5 暴露文件。FactorSeq 按上市偏移 91 日筛选，1%/99% 缩尾，至少 20 个样本。连续传递 value、valid、gap、never，年龄上限 252 日。FactorPerf 用上一日有方向的原因子与相邻 `adjprice.close` 日收益，最少 50 个样本，核 IC、spread 百分点及有效掩码。首日未成熟，不用未来值。两者均核对跨片、断点续算和整段结果。 |
| 必须重算已有块 | [factormarket](../../src/data/preprocess/factor_sequence/processors.py)，fit 2011 起，predict 取实际配置 | 独立于 `market` 块。读 000985.CSI、市场风险和三张事件表，统计使用昨日以前 120 日、最少 60 个有效值。事件年龄保留更早历史。本次两日风险源有修订，核各事件确认、未知、年龄和时间因果性。 |
| 必须重算 | 已有[月度股票池](../../src/res/universe/prepared_universe.md)及[年度组合输入](../../src/res/portfolio/construction/annual_inputs.md)，单独处理 | 月度 all/top 先核实公告历史，既有失效快照需用 `prepare_from_sources(dates, verified_warning_history=True)`，该接口可写日表，只能在另行授权的独立根使用。年度 2017 起 market 含行业及收盘至下一交易日收盘、开盘、VWAP 收益，membership 读 top-1000 含排除列。首次交易日的价格改动会影响上一年的末日。普通日更、训练与续测不会修复全部历史。 |
| 建议重算 | 非正式分析、研究和模型快照 | 对使用新口径的 IC、行业归因、图/事件上下文、标准化缓存、训练折、特征选择和测试数据重新出具版本化结果。不可覆盖已有已发报告。对历史模型可先用固定权重和同批样本评估输入差异，须另获执行授权。 |
| 暂不处理 | 训练、预测、交易与收益交付 | 按模型实际配置和特征清单追溯 FactorSeq V4 Graph/V5 Events、因子模型、华泰及日周线模型。GP 原始与残差标签、RL 估值、[持仓准备缓存](../../src/res/portfolio/construction/prepared_market.py)、风险约束、事件动量策略、T50、Screen、RevScreen、Reinforce 均需评估。后续按新构建重训、推理、组合和含成本回测分别授权，原始交易和已发布预测保持完整。 |

上述月度和年度缓存不在本轮手动候选的自动发布清单。冻结切换方案时须单列新根、原指针和读取进程。在统一候选源下经授权后，年度入口为 `.venv/bin/python scripts/2_data/.4_rebuild_annual_portfolio_inputs.py --year 2024 --year 2025`，按实际年份重复参数，去掉年份则覆盖所有可用年度。该命令会发布指针，不能直接指向生产。按[实际实现](../../src/res/portfolio/construction/annual_publish.py)验证年度全量日期、稀疏成员覆盖、行业、三种价格端点、跨年衔接，并与日表逐键比对。已打开的读者可能仍固定旧文件，切换或回退时都需重新固定一致的一代。

### 准入缺口与切换测试

1. [序列入口](../../src/ops/maintenance_jobs/factor_sequence.py)在隔离运行时 `allow_repair=False`。先按 T 做 `日历 × 去重后的源表` 反连接，再减去本代计划将创建并验证的集合，所有剩余缺日都须阻断。尤其检查 `analyst_recognition, uppct_npro_3m, rec_npro_3m, dtop, turn_1m, turn_3m, ff_r2_1m, mom_1m, mom_3m`。fit/predict 至少重叠 60 日，fit 末日不得早于 T−10，predict 覆盖 T，共同证券值与掩码一致。已有计划检查不等于实物检查。
2. 行情补充的生产衔接需独立验证。[复权价新鲜度](../../src/data/util/prices/adjusted.py)读 `.source.json`，绑定 day、上一日 adjprice、上市描述和输出戳。影子 day 禁止作为生产候选。覆盖层的复权价文件若脱离其输入版本，后续恢复、历史检查或直接用 `day × adjfactor` 的查询可能还原旧口径。切换预演必须在隔离克隆中核对日线直读、复权价、上市首日、重验与下一日增量，确保绑定同一经核定来源，回退时同步恢复来源与回执。不得仅补写文件戳以跳过校验。
3. [调用顺序](../../src/ops/maintenance_jobs/financial_replay.py)先 values 再复权衔接。若批准项涉及原始股本、流通市值、涨跌幅或财务底表，须在 values 之前形成统一的冻结输入，不能塞进只改 adjfactor 的衔接阶段。日更追赶时按最早受影响日传播，滚动风险和事件年龄保留截至 T 的后缀，成熟统计另补最后数日。调度和旧进程均不得读写新候选。
4. 基准记录实际实现。master 的业务公式作为对照，Alpha158 的分区读取、UMR 局部滚动、FF3 组合聚合和微观分钟处理已含 Polars 或 torch。保留这些阶段的库版本、计算路径和独立小样本，不能把两端共用的内核当作独立验算。

## 4. 本机只读交叉检查

以 20250422 为本机可复算截止示例，按 `DB.dates`、`DB.DBPath.PathExact`、`DataBlock.preprocess_dates` 读主路径和表头，不调用补数、日更或训练。容量为物理文件长度的十进制近似，不能替代服务器盘点。

| 层 | 实际可见范围或数量 | 对计划的含义 |
|---|---|---|
| adjprice 与 5/10/20 日 | 20050104～20250422，各 4,930 个分区。复权价约 620 MB，三类合计约 3.79 GB | 以 2005 为起点的旧 adjusted 摘要另需前一交易日 adjprice，本机主路径缺该日。完整行情候选需核对 19970102 起的 day 来源和首日空前序，不能以本机存量验证。 |
| CNE5 | 五类各 4,930 个分区，共约 2.07 GB | 仅表明分区存在，历史行业、估计池和权重仍需重验。 |
| 周排名和股票池 | 20100104～20250422 共 3,715 个周排名文件，约 157 MB。top-1000 有 2,012 个分区 | 全部 2,012 份表头均含 date、secid、loser，其中 58 份含 warnst。用已有排名在内存更新 20170104、20210225、20250418，排除 73、105、148 只，旧标志差异均为零。该测试验证列映射，不证明原排名正确。top-1000 在代码中用负切片，不能按固定 1,000 行验收。服务器已只读核对 2,456 份表头，top-1000 为 2,413 份、top-500 为 41 份、组合指数为 2 份，均含 date、secid 和 loser，前两类另含 warnst。 |
| 相关衍生与标签 | 日内风险仅 115 日，Alpha158 未发现主路径分区。七项收盘标签合计 34,433 个，六项开盘/VWAP 独立标签主路径均空 | 不适合仅凭本机复制品验收完整 UMR、Alpha158 和价格标签历史。 |
| fit 与 predict | fit/day、fit/indus 截于 20241227，fit/week、fit/style 与 fit/y 至 20250422。fit/day 和 fit/week 均有历史归一化文件。未见 y_lag0、y_raw5、y_open、y_vwap、factorseq、factorperf 两类块。factormarket 却到 20261218 | 冻结条件不满足，各块最后日期不能相互推定。 |
| 序列源 | 20110104～20250422 有 3,473 个交易日。按每天 32 个物理源计，应有 111,136 个文件键，现有 22,196，缺 88,940。CNE5 暴露在该段无缺日 | 这是本机候选生成前的主路径盘点，未减后续计划创建项，不能外推服务器。 |

仅以盘点得到的 D、A、T 与实际计划生成目标表。恢复每一批时同时检查日期清单、计算版本、输入指纹、输出内容和回执。文件可读或旧统计齐全不足以证明新口径完工。
