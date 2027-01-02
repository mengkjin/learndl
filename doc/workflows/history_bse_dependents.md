# 北交所量价基线的下游准入

范围限于[原始取证](history_bse_sources.md)中 20211115、20211116 两个交易日的独立修订。下列检查属于新手动候选。固定旧提交的财务 v4 不读取此规则，不接收新任务，不复用该候选回执。当前只做准备，正式启动与切换均须另行确认。

## 计算顺序

1. [行情准入](../../src/ops/maintenance_jobs/financial_bse.py)验证物理代码、换码、原始行和价格连续性，上市表由 CNE5 范围独立冻结。[依赖准入](../../src/ops/maintenance_jobs/financial_bse_dependents.py)核实日内输入、历史风险表、分钟块与原值证券网格。按文件相对于冻结数据根的路径保存 SHA-256。日行情、日估值须在冻结前完成定向重取。清单和 values 之前仅验证修复后的基线，旧快照不能通过补丁续用。回放原始层只读，候选写上层。
2. 继续从统一基线计算财务、市值、研报比率、市场收益及其依赖。22 个研报公式因子保持全历史要求。另一个 `price_potential` 使用目标价与当日收盘，单列在量价范围内。
3. 复权步骤核对日行情未覆盖本次原始修订，再重建上市价、adjprice 等。两天均用同版日行情、日估值、资金流和 5 分钟数据运行[股票风险](../../src/res/derived/daily_risk.py)及[市场风险](../../src/res/risk/market_daily.py)。股票风险按日写两个完整分区，按报价证券集核对。市场表按日期替换两行，保留其余日期、列和原顺序，整表一次发布。验收再按两日实存量价、股本核对证券换手与流通市值加权的市场换手，并逐格核对非修订日。两行风险必须有限，两个股票分区及一个市场表分别留回执。缺分区、缺源或市场日期重复即拒绝。
4. 清理读取缓存，运行 components。四个 `umr_raw_*` 读取上述股票风险及超额收益，保留原全历史范围，移动到风险刷新之后。另加下表的 97 个因子。四个 `umr_new_*` 保留在 residuals，等 CNE5、公告与成熟残差链就绪后再算。周排名与已有股票池排除列、5/10/20 日 K、已有 Alpha158、微盘指数及华泰面板沿用[全量回放顺序](history_lineage.md)。
5. 已有日、周因子统计按完整历史和成熟日期重算，包括未改原值但收益或行业暴露已变的因子。已有 fit、predict 块沿用冻结日期，补足 holding、trading、hf_momentum、hf_liquidity 和 factormarket。day、dayohlcv、week、market 与估值、预测、动量、波动、相关、流动性等类别继续由共享步骤处理。FactorSeq、FactorPerf 在其专属阶段读取新版原值与统计，不重复发布。历史实验包、模型、预测、组合不自动升级。

## 新增原值窗口

交易日偏移针对每个受影响日分别取并集，含首尾。每月按 21 个交易日，n 为 1、2、3、6、12。见 [交易日窗口定义](../../src/proj/cal/cal.py) 与 [FF3](../../src/res/factor/defs/stock/level0/behavior/behavior_ff3.py)。只限新增依赖，原有全量因子不会缩短历史。

| 原值 | 数量 | 从源日向后偏移 |
| --- | ---: | --- |
| amt_cv、turn_cv、turn、illiq、mom、mom_mdr、ret_std、price_weiskew 的五个期限 | 40 | 0～21n−1 |
| FF3 的 mom、r2、alpha、resvol、resskew、reskurt | 30 | 0～21n，前一日流通市值与 PB 再影响一个交易日 |
| lncap、lncap_free、lncap_liq、lockedstk、price_potential、holding_act_weight、holding_rel_weight、holding_rel_median | 8 | 当日，基金相对权重还受全市场分母影响 |
| mom_slicevol1m、skew_slicevol1m、ampl_slicecp1m、inday_amap_orig、inday_trend_avg、inday_trend_std、mom_high_pstd、mom_high_volcv、vol_high_std | 9 | 0～19 |
| bsact_neg_1m、bsact_pos_1m、flow_small、flow_medium、flow_large、flow_exlarge、flow_elsm | 7 | 0～20 |
| turn_unexpected、mom_ltampl_v1、mom_12m_1m | 3 | 分别为 0～83、0～159、21～272 |

核对已存分区、因子自身更新日历及统计引用日期。保留非例行发布日，缺档、重复证券或与映射后当日证券集不符时阻断。验收从冻结交易日历和物理分区复原范围，检查阶段、日期和写入回执。历史值是比较对象，不能直接证明新值正确。市值加权、市场成交额、FF3 和回归可能改变其他股票，数值差异仍须逐批登记复核。

本次保持存量股息率不变，新增行无可见股息率，DTOP 的缺失与填零口径不变。仅依赖资金流的两个 flow_corr、仅依赖分钟的高频因子，以及读取中证全指和中信行业指数的[三个市场事件](../../src/res/factor/defs/market/level0/market/event.py)不因这两日量价单独重建。若追加股息率、状态或更早精选层历史，须重新界定范围和冻结输入。

## 分钟及市场链

- 六个日内和日频交叉因子需要 20 日窗口。两日源向前、向后各 19 个交易日，共 40 个交易日，沿用 [MKLINE](../../src/data/loader/min_kline.py) 的 min 优先、5min 备选。逐日绑定这两类已存源，覆盖上市筛选后 min 为空的回退路径。两日风险必须有 5min。不能用日线虚构缺失的分时成交。
- 只读检查已有 fit、predict 块日期轴和 `trade_` 旧名。15m、15mt 读 15min，30m、30mt、30mcont 读 30min，独立旧实验 15m_original 读 min。这些处理器按日换手率分配分时换手，部分还用前收。若已有块含目标日，必须有对应分钟源，按新旧证券码映射后核实交集。零交集保留块。非零交集或不支持的存储格式阻断准入，需先单列分时修复及回执。现有夜间写入器会连带写训练归一化文件，历史统计期止于 20161231，本次不借用该路径。15mraw 不读日行情。
- [market](../../src/data/preprocess/processors/market.py) 使用含当日在内的 120 日滚动风险及微盘指数等收益。[factormarket](../../src/data/preprocess/factor_sequence/context_audit.py) 以此前 120 日作参考，影响可至后 120 日。两者均检查已有块全段，不依赖旧缓存。

## 服务器只读实查

北京时间 2027-01-02 02:37，探针读取服务器生产源，正常完成。结果保存在本机 `results/custom/history_governance/server_bse_latest.uUG2enFK/probe_1.jsonl`，SHA-256 为 `8a9fbe9e33cba5beafb6bd862de9591a49317ac8b62dc8e13c1ee58e96aeb3f0`。实机映射摘要与历史取证记录一致。

| 核查项 | 实机结果 |
| --- | --- |
| 因子原值 | 97 个因子的 1,798 个目标分区全部可读，映射后证券键无空值、无重复。本机缺失的 143 个因子日在服务器全部存在。探针检查了文件和键完整性，冻结预检仍须逐日比对上市证券集合。 |
| 分钟源和已有块 | 20211019～20211213 共 40 个交易日的 min 和 5min 分区均存在。20211115、1116 的 min、5min、15min、30min 均可读，映射后与当日修订证券交集为空。六类 fit 块均覆盖两日且证券轴无交集，六类 predict 块日期轴均不含两日。 |
| 股票和市场风险 | 两日 daily_risk 分区分别有 4,606、4,609 个唯一证券键，无空键。市场风险表共 4,128 日，日期无空值和重复，两日各一行且八项指标均为有限值。两日 day_moneyflow 分别有 4,530、4,533 行，均无当日修订证券。分区完整性已确认，缺失的个股分钟及资金流观测保持既有计算语义，不补造交易。候选风险结果须复核这些证券的覆盖、缺失及市场聚合。 |

此次实查解除北交所生产源的分区存在性及分钟块交集疑问。启动前仍须在独立冻结快照核对行情控制行、因子上市集合、分钟和资金流路径、风险分区及内容指纹。当前实查未生成正式准入回执。全局阻塞见[启动决策](history_governance.md#正式启动仍待核对)。

## 本机复核与复跑入口

本机交易资料截止 20250422。20211115～20221222 窗口内共核对 97 个新增因子、1,798 个因子日，1,655 个已存分区的证券集均与当日上市表一致。缺 143 个日频分区，分别为 ff_r2_1m 16、mom_1m 15、mom_3m 48、turn_1m 16、turn_3m 48。它们均为 FactorSeq 输入。本机缺这两日 5min，market_daily/risk 仅有 20241101～20250422 的 115 日。这些缺口仅见于本机样本。

- 单独导出命令为 `.venv/bin/python -B -m diagnostics.history_202701.history_bse_coverage`，只读本机已存因子，按运行时间新建结果。此次位于 `results/custom/history_governance/bse_grids/20270101T153754542187Z/`，factor_dates.csv 逐键列出覆盖状态，coverage.csv 按因子汇总。重新生成的 price_history.json 位于同一结果根的 prices/20270101T153741280108Z。不能拿这些文件代替正式快照核验。
- 依赖检查入口为 [check_grids、risk_targets、risk_inputs、verify_plan](../../src/ops/maintenance_jobs/financial_bse_dependents.py)。由手动候选预检与验收调用。已绑定的输入发生变化须另行复核，不能沿用其他代次的核对结果。
- 隔离单测命令为 `.venv/bin/python -B -m unittest diagnostics.history_202701.check_financial_bse_dependents tests.automation.test_financial_adjustments`。仅临时目录和模拟发布，不启动回放。
