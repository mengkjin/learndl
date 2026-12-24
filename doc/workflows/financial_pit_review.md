# 财务数据冲突处理与 PIT 补充

财务快照按查询截止日选取当时可用的版本。同一证券、报告期和可用日内再比较 `update_flag`。数据商补录、证券代码变更或财报重述，都可能让同一报告期出现多个候选值。用公开披露还原每个版本的值和可用日。

## 取证与判定

1. 从 `Financial PIT conflict` 日志收集表名、字段、`secid`、`end_date` 和公告日，合并重复告警。通过 `DB.load()` 保留全部原始候选值、供应商代码 `ts_code`、`ann_date`、实际公告日 `f_ann_date`（如有）和 `update_flag`。确认旧、新代码是否属于同一发行人，以及报告期是否落在项目证券映射的适用区间。参见[发行人历史映射](../../.resources/default_data/mapping/financial/issuer_history.csv)。
2. 优先查交易所、法定披露平台或发行人发布的原始报告及更正公告。记录公告标题或编号、原始链接、页码或表名、公开日期及能确认的时刻。核对合并口径、报告期、累计或单季、币种、金额单位及分母。能直接引用的字段记录原文值，派生字段记录原始数值、单位和算式。以项目字段口径复算，例如杠杆中 `debt_to_assets` 是百分比，`debt_to_eqt` 是倍数。核对每股指标时，以项目定义选定期末股本或其他明确分母，区分项目的 `diluted2_eps` 核对口径与财报列示的稀释每股收益。参见[财务对账实现](../../src/data/loader/financial_reconciliation.py)。
3. 区分首次披露、正式重述和供应商错误。首次披露及每次确认的重述分别保存。后来公告列出的历史比较数，只能用于该公告已可用的查询，除非同时找到更早披露该数值的证据。供应商日期、财报期末日和 `update_flag` 都需要结合原始公告核实。单凭代码新旧、候选值顺序或看起来更合理的数值不足以确认。
4. 若现有 PIT 对账已能用当时可见的同口径报表唯一匹配，保留该结果即可。需要补足证据时，继续保留候选值和待查原因，让未消解的冲突在查询中保持缺失。若已有证据表明某日起必须显式屏蔽该字段，使用 `unresolved`。确认公告撤回该字段时使用 `withdrawn`。两者在当前读取器中都保持缺失，直到后续有效版本出现。

### 利润、折旧摊销与费用率

`ebit`、`ebitda` 保留供应商定义。单列利息费用在本地一般企业合并样本中从 2018 年中报的 233/3,996 份上升到三季报的 3,079/3,834 份。因此独立自算从 2018 年三季报开始，限定 `report_type=1` 和 `comp_type=1`。口径为利润总额加非负的单列利息费用，计算 EBITDA 时再加同一次披露的折旧、无形资产摊销、长期待摊费用摊销及单列的使用权资产折旧。前三项必须齐全。利扬芯片 2020 年上半年的自算 EBITDA 为 63,667,629.88 元，按万元保留两位小数后与[招股意向书](https://vip.stock.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=6667514&stockid=688135)一致。两套供应商候选的折旧摊销差额相同，自动对账保持保护。[该期人工补充](../../.resources/default_data/supplement/financial/income/688135.json)使用核实过的同一供应商原行。

对同一优先级的合并利润表候选，先核实代码、公司类型、收入、营业利润、利润总额和净利润一致。只用同证券、同报告期、同实际披露日的唯一现金流量表明细，核对每一原行的 EBITDA 与 EBIT 差额。先核对完整的三项折旧摊销，有单列的使用权资产折旧时再核对四项。两套口径命中不同原行、最高优先级明细互相矛盾或金额为负时均保留冲突。两列不能跨行组合。研发费用用同日管理费用含研发占收入比及期间费用率共同核对。仅接受唯一命中。证据不全、来源矛盾或仍有多解时，保持缺失并记录候选。

金融企业的利息属于主营业务的一部分。复核 2019 至 2022 年半年报和年报时，排除本轮冲突证券，每期取最早同日最高优先级无并列的合并表。`comp_type=2` 样本有 42 家、326 份含 EBIT 的报表，包括非银行企业。322 份提供利息支出，直接加回利润总额没有一份命中。以营业利润加其他业务成本和列示的资产减值损失可匹配 134 份。若未列示资产减值，另试同版现金流量表的资产减值准备，可再匹配 94 份。三项折旧摊销齐全时，145 份中有 142 份与供应商利润差额一致。这些是局部对账依据，不能当作统一的供应商公式。

- 对已核对的银行 001227、601187、601528、601665、601825、601963，仅在 2019 年末至 2021 年末的冲突中用上述银行口径区分已有的多个数值。齐鲁银行 2020 年[招股意向书摘要](https://money.finance.sina.com.cn/corp/view/vCB_AllBulletinDetail.php?id=7226064&stockid=601665)列示其他资产减值损失 6,618 千元，与同版现金流量表一致。EBITDA 还需原行差额验证。期货企业 600927 不适用银行规则。
- 对[颖泰生物](../../.resources/default_data/supplement/financial/balance/920819.json)只修正净额 `cip`，保留合计。对[三祥科技](../../.resources/default_data/supplement/financial/indicator/920195.json)分别使用 2022-04-30 和 2022-06-03 起可知的流动负债，复算两版现金比率。对[安达科技](../../.resources/default_data/supplement/financial/indicator/920809.json)复核分子中的其他应收款。对[佳先股份](../../.resources/default_data/supplement/financial/indicator/920489.json)及[数字人](../../.resources/default_data/supplement/financial/indicator/920670.json)先复核年初投入资本，再由可见口径核对下一季 ROIC。
- 日报合并运行中、暂停和结束任务的完整分段日志，按表、字段、证券、报告期和实际披露可用日去重。同步延迟、候选值变化及未验收项须单列说明。日志只有分列候选时，需用服务器原行重放确认配对。无新增告警不构成历史修复验收。

### 自由现金流和每股营收

自算现金流的冲突日志列出原表、字段和候选值。复查同一实际披露日、同一优先级的合并报表时，按[现金流计算规则](../modules/data_pipeline.md#financial-statement-singletons-loaderfinancial_datapy)核对利润表与筹资明细。利息费用正负号相反、不同披露版本之间的空值和明确撤回的字段均不能直接补齐。字段级修正需要与对应报表的实际披露日对齐。

益方生物 2021 年一季度合并利润表把利息支出以括号列示。附注确认其为租赁负债利息支出，项目按正的费用金额入库，再用于计算公式的扣减项。所得税费用按同一报告的调节表确认为零。见[益方生物补充](../../.resources/default_data/supplement/financial/income/688382.json)。

复查每股营收时，检查更正公告涵盖的全部年度。供应商新旧代码有时都返回重述后的数，原始值会被提前覆盖，即使没有冲突告警也要核对。参见[科达自控 2023 年的两个版本](../../.resources/default_data/supplement/financial/indicator/920932.json)。仅营业收入重述时，按[每股指标对账规则](../modules/factor_engine.md)检查原股本是否仍可用。

## 2026-12-23 增量核验

[增量清单](../../configs/automation/financial_pit_20261223.csv)保留 10 个日志键。海昌智能 2022 年报两种代码共用同一披露时间线。合并后三批冻结清单共 471 个键，按任务范围过滤，与日志累计数分开统计。

- [昆工科技](../../.resources/default_data/supplement/financial/indicator/920152.json)的两期 EPS 和一期扣非净利润分别登记首报和追溯调整，调整自 2026-04-29 可用。
- [海昌智能](../../.resources/default_data/supplement/financial/indicator/874519.json)两期合并毛利额按质保费用调整后的成本计算，自 2025-04-29 生效。仅排除旧代码 2025-06-25 两条过时字段，保留其他字段和上市前后的发行人映射。
- [利尔达](../../.resources/default_data/supplement/financial/indicator/920249.json)及[佳先股份](../../.resources/default_data/supplement/financial/indicator/920489.json)保留原始读值，四期扣非净利润按 2026-01-30 更正公告列示金额，自次日生效。

合计 12 个字段版本和 2 条定向排除。上线时核对供应商原行、首版、更正和后续版本的接替，尤其要复核依赖原行的 6 个首版。新一轮使用 v4 的披露、优先及估值复核阶段。核对已有 v3 计划和未决证券集合，按增量窗口复用已验项。自 2025-04-29 起，在估值复核中先检查扣非筛选影响的 etop_augment，再检查 valuation_augment。以统计、数据块及后续阶段的落地回执验收。

## 2026-12-22 增量核验

[新增清单](../../configs/automation/financial_pit_20261222.csv)记录 23 个原日志键，其中 6 个补全旧清单中没有候选的历史键，合并后全范围 461 键。原始候选和逐版选值分开保存。核对 59 个字段版本的生效前后，不能把最新值回填到原日志日。供应商日期早于可信披露的字段保留空窗。年报分季比较列须另证属于季报更正。见[逐版复核](../debug/pit.md#逐版复核)。

`pit_review` 与 `income_review` 使用 v3，先逐项留证，再优先比对 65 个因子的已有日期。杠杆直接依赖的变更传递到风险阶段。沿用原任务、范围和总账，核查各阶段实际完成凭据。前期暂用和歧义项继续跟踪。

### 增量回放与分区验收

1. 保留原 `progress.sqlite`、任务版本、冻结日期及 `writes`。12 月 22 日采用 v3，12 月 23 日采用 v4。首次接入时按 v2 的任务、依赖和代次核对已完成的日期，检查补充输入快照。每次修订复用前逐日检查已存分区的证券集合，包括在途 v3 回执。列入 `scope/priority.recheck` 的旧回执须另查 `universe_verified`。只把有回执且不受本次修正影响的日期列入 `scope/priority.reused`。没有可用基线的日期全截面比较。当前分母仍按 `scope/reviewed` 统计。旧版若已将整个任务标为完成，可按[维护说明](../../configs/automation/README.md#continuous-data-maintenance)单独登记 `priority_evidence` 复核，运行中的任务保持原配置。
2. 后续补充批次须复核[直接依赖和窗口](../../src/ops/maintenance_jobs/financial_delta.py)、优先因子起日及下游依赖，按原流程调整相关阶段修订。改公式、改映射规则或重建供应商原表时更新增量核对契约，不能只比较补充输入。输入按实际披露版本和供应商排除日分别对比，删除及改期同时看旧、新两侧。仅改引用不改变数值快照。无法确定影响终点时保留至冻结范围末尾。
3. 对有基线的普通分区，保留原因子全截面计算和严格校验，仅比较并更新涉及的证券。行业排名变化和标准化组合必须检查全截面。对同一分区合并多个修正，按 `writes` 汇总下游。核对 `corrections` 对应因子的左闭右开候选区间与冻结日期的交集，另查实际因子写入、统计和 DataBlock。该回执不代表冲突已核销。
4. 证券集合校验失败时按同阶段同分区检查 `universe_errors` 和 `values`。两次相同失败后，输入未变时跳过该分区的计算，继续独立分区。修复后使用新进程复核。相应 `values` 回执出现后保留原错误供追溯。未解决时阶段保持待处理，禁止以进度百分比代替下游验收。详见[维护说明](../../configs/automation/README.md#continuous-data-maintenance)。

## 2026-12-19 冲突核验与维护顺序

[固定核验清单](../../configs/automation/financial_pit_20261219.csv)首版按纽约时间 10:00 前可见日志冻结，包含日报的 438 键及其后 5 个 EBITDA 键。第二版登记 10:26 新见的利尔达 ROIC，共 444 键。340 个旧键缺少日志候选，保留为 `legacy`。清单按字段计数，同日 EBIT 和 EBITDA 分别留证。新增告警继续在日报跟踪，扩充冻结范围须另行登记。清单的 `review` 和 `preferred_candidate` 只供核查。PIT 读取器只按相应证券的补充文件应用人工修正。

本次核对服务器 29 家、35 个披露版本的 58 项原始候选。23 个双字段版本均核实来自同一最高优先级合并原行。50 项按确认方案补充，标为 `supplement`。另外 4 项经用户指定暂用原值，在字段来源中标为 `provisional`，见[争议记录](../../.resources/default_data/supplement/financial/PROVISIONAL.md)。记录文件仅供人工复核。暂用项不得因查询返回数值或告警消失核销。

1. `financial_replay` 先运行 `pit_review` v2。在同一进度库冻结 `scope/disclosures`，按表、字段、证券、报告期、可用日保存 `disclosures` 回执。查看原行、披露前后和补充生效前后的 `pit`。观典防务按 [832317](../../.resources/default_data/supplement/financial/income/832317.json) 归档，2021-10-29 起生效，2022-05-25 起映射到 688287。
2. `candidate_check` 分别标记原表同日最高优先级候选一致、不同、无原行或日志未列候选。同版两项都有建议值时，`preferred_pair` 另查二者能否在同一优先级的一条合并原行上找到。服务器和本地的历史分区可能不同。核对原行后还要核实撤回、口径和披露日。
3. 七个银行版本保留原有自动冲突保护。兰州银行 2019、2020 年报沿用同次 IPO 审计披露中无并列的 2018 年报银行口径，2019、2020 年中报的较早版本亦能复现该口径。选择依据见[兰州银行](../../.resources/default_data/supplement/financial/income/1227.json)、[厦门银行](../../.resources/default_data/supplement/financial/income/601187.json)、[瑞丰银行](../../.resources/default_data/supplement/financial/income/601528.json)和[齐鲁银行](../../.resources/default_data/supplement/financial/income/601665.json)。永安期货两期均取金融企业合并原行。不得把单一披露的处理扩大为通用公式。
4. 天亿马 2021 年中报和九号公司 2019 年报的四个字段标为 `ambiguous`，保留排序线索和冲突保护。天亿马两组折摊差额均为 3,521,783.76 元，扣净利息可解释两组差值，仍差 62,167.27 元才能复现较低组 EBIT。九号公司两组差额均为 63,265,077.03 元，较低组含资产减值，较高组含信用减值利得。继续核对供应商对净利息、资产减值和信用减值的处理及对应披露版本。[天亿马招股说明书](https://vip.stock.finance.sina.com.cn/corp/view/vISSUE_RaiseExplanationDetail.php?id=7619432&stockid=301178)、[九号公司合并利润表](https://static.cninfo.com.cn/finalpage/2020-09-30/1208515297.PDF#page=155)
5. `observed` 只表明当日读到数值。`blocked`、`missing`、`version_missing`、`source_missing` 分别表示存在受保护的查询、可用日缺值、缺少对应原行、缺分区或字段。46 个字段的补充生效日晚于日志日期，日志当日的 `missing` 要结合生效日快照判读。特别是[利尔达](../../.resources/default_data/supplement/financial/indicator/920249.json)使用 6 月 30 日公开的申报稿，从 7 月 1 日起读到 4.7828%。取证完成后先执行 `income_review` v2，再续接原有阶段。相同因子日期只比对一次，保留旧进度及待向下游传递的实际写入。

## `supplement` 入库要求

### 按证券归档，按报告期读取

供应商财务数据按报告期分区，因为下载、更新和读取通常以一个报告期的全市场数据为单位。人工补充通常围绕单个发行人取证，因此每张财务表按 `secid` 归档。核对同一发行人的跨期数据时，可以在一份文件里看到首次披露、后续重述和对应证据。

`DATAVENDOR` 初始化时将少量补充文件读入内存。整行补充按表和 `end_date` 追加到对应的原始报告期切片。字段级补充先按表和字段查找，再按查询所需的报告期筛选，随后参与 PIT 版本选择。文件归档粒度只影响维护，`end_date` 决定记录属于哪个报告期，`ann_date` 决定该版本从哪天可见。参见[财务数据管线](../modules/data_pipeline.md#financial-statement-singletons-loaderfinancial_datapy)。

### 文件和字段

- 路径为 `.resources/default_data/supplement/financial/<table>/<secid>.json`。表目录取 `balance`、`income`、`cashflow` 或 `indicator`，文件名使用项目整数 `secid`。整理和新增都在对应证券的 `filings` 数组内完成，按 `end_date`、`ann_date` 升序。一个表、证券、报告期和 PIT 可用日只允许一条记录，同次披露修正多个字段时写在同一个 `fields` 中。
- 每项 `scope` 包含整数 `secid`、`end_date` 和 `ann_date`。日期用 `YYYYMMDD`。在 `published_at` 保存可核实的实际公开日期，已知时刻时使用带 UTC 偏移的 ISO 8601 时间戳（如 `2026-04-28T18:00:00+08:00`）。根据中国时间和策略决策截点设置 `scope.ann_date`，表示日频查询最早可使用该版本的日历日。仅知日期或发布时间已过当日截点时，使用下一日历日。历史格式兼容只提供 `scope` 的记录。
- 优先使用 `fields` 做字段级修正。每个字段必须有有限的数值 `value`，或使用前述两个缺失标记之一。字段级修正由加载器赋予优先级 `99`。每个修正都要有 `source`，可在同一披露内共用，也可按字段分别填写。新记录须提供可复核的原始披露定位、取值或计算依据。若不同字段的公开时间证据不同，可分别记录 `published_at`，并检查所用可用日对每个字段都成立。
- 只有需要补齐整份原始披露且已核实整行时才使用 `row`。它与 `fields` 二选一。行内 `secid`、`end_date` 及实际公告日期列须匹配 `scope`。财务三表对应 `f_ann_date`，指标表对应 `ann_date`。行内填整数 `update_flag: 99`，保留原公告的 `ts_code`。
- 数据商把已核实错误的候选挂在错误日期，且普通版本选择仍会使其提前出现或覆盖正确修正时，在对应字段的 `vendor_ann_dates` 列出原供应商日期，并在 `source` 写明排除依据。排除仅作用于该表、证券、报告期、字段和列出的日期，但会排除该日该字段的所有供应商候选，因此先核实正确版本已被保留或补回。同日能靠字段修正确认时，优先使用修正本身。供应商原始分区始终保留。
- 仓库只维护上述 JSON 布局。单披露旧 JSON 和 `fields.csv` 由当前读取器兼容。迁移时随新版读取器发布，旧布局中的同一条记录须随迁移移除，避免重复载入。

昆工科技的 `ocfps` 在首次披露及 2026 年重述时分别生效，相关报告期和披露可用日都在同一份证券文件里。安达科技使用招股材料里的 2022 年三季度合并资产与负债复算三个杠杆字段，并逐字段排除误挂在 2023 年三季报日期的候选。可参照[昆工科技补充](../../.resources/default_data/supplement/financial/indicator/920152.json)、[安达科技补充](../../.resources/default_data/supplement/financial/indicator/920809.json)和[完整资产负债表补充](../../.resources/default_data/supplement/financial/balance/600816.json)。

## 验收与历史回放

1. 用实际 PIT 接口检查首次生效前一日、生效日、每次重述前一日和生效日。确认新版本只从相应可用日生效。对隔离供应商日期的修正，再检查该日、后续有效披露、同一记录的其他字段和其他证券。涉及明确缺失时，检查季度差分、TTM 或下游填充是否保持缺失。
2. 比对原始分区和 PIT 查询结果。仅整理文件布局时，比对迁移前后的完整记录、字段排除和可用事件，已存产物只在输入或输出实际变化时才需要回放。运行财务补充和维护回归。

   ```bash
   .venv/bin/python -m unittest tests.data.test_financial_supplements tests.data.test_free_cash_flow tests.data.test_financial_reconciliation tests.data.test_earnings_review tests.automation.test_financial_replay
   ```

3. 2026-12-19 的 `income_review` 单独比对受影响的 13 个存量因子，复用既有回放任务和写入回执。独立自算字段按查询生成，现有估值因子保留供应商定义。
4. 若已发布的因子、CNE5 风险数据、残差、标签或 DataBlock 受影响，确认直接依赖和滚动窗口，按存量产物冻结受影响范围。在连续维护配置中登记历史修复任务，保留稳定的任务 ID、阶段 ID 和数据修订标识，按项目规则持久化进度和回执。发布后对比修复前后输出，并抽查范围外日期。参见[连续维护配置](../../configs/automation/continuous.yaml)与[回放运行手册](../../configs/automation/README.md#continuous-data-maintenance)。
