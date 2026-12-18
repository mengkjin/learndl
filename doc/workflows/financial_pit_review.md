# 财务数据冲突处理与 PIT 补充

财务快照按查询截止日选取当时可用的版本。同一证券、报告期和可用日内再比较 `update_flag`。数据商补录、证券代码变更或财报重述，都可能让同一报告期出现多个候选值。用公开披露还原每个版本的值和可用日。

## 取证与判定

1. 从 `Financial PIT conflict` 日志收集表名、字段、`secid`、`end_date` 和公告日，合并重复告警。通过 `DB.load()` 保留全部原始候选值、供应商代码 `ts_code`、`ann_date`、实际公告日 `f_ann_date`（如有）和 `update_flag`。确认旧、新代码是否属于同一发行人，以及报告期是否落在项目证券映射的适用区间。参见[发行人历史映射](../../.resources/default_data/mapping/financial/issuer_history.csv)。
2. 优先查交易所、法定披露平台或发行人发布的原始报告及更正公告。记录公告标题或编号、原始链接、页码或表名、公开日期及能确认的时刻。核对合并口径、报告期、累计或单季、币种、金额单位及分母。能直接引用的字段记录原文值，派生字段记录原始数值、单位和算式。以项目字段口径复算，例如杠杆中 `debt_to_assets` 是百分比，`debt_to_eqt` 是倍数。核对每股指标时，以项目定义选定期末股本或其他明确分母，区分项目的 `diluted2_eps` 核对口径与财报列示的稀释每股收益。参见[财务对账实现](../../src/data/loader/financial_reconciliation.py)。
3. 区分首次披露、正式重述和供应商错误。首次披露及每次确认的重述分别保存。后来公告列出的历史比较数，只能用于该公告已可用的查询，除非同时找到更早披露该数值的证据。供应商日期、财报期末日和 `update_flag` 都需要结合原始公告核实。单凭代码新旧、候选值顺序或看起来更合理的数值不足以确认。
4. 若现有 PIT 对账已能用当时可见的同口径报表唯一匹配，保留该结果即可。需要补足证据时，继续保留候选值和待查原因，让未消解的冲突在查询中保持缺失。若已有证据表明某日起必须显式屏蔽该字段，使用 `unresolved`。确认公告撤回该字段时使用 `withdrawn`。两者在当前读取器中都保持缺失，直到后续有效版本出现。

### 自由现金流和每股营收

自算现金流的冲突日志列出原表、字段和候选值。复查同一实际披露日、同一优先级的合并报表时，按[现金流计算规则](../modules/data_pipeline.md#financial-statement-singletons-loaderfinancial_datapy)核对利润表与筹资明细。利息费用正负号相反、不同披露版本之间的空值和明确撤回的字段均不能直接补齐。字段级修正需要与对应报表的实际披露日对齐。

益方生物 2021 年一季度合并利润表把利息支出以括号列示。附注确认其为租赁负债利息支出，项目按正的费用金额入库，再用于计算公式的扣减项。所得税费用按同一报告的调节表确认为零。见[益方生物补充](../../.resources/default_data/supplement/financial/income/688382.json)。

复查每股营收时，检查更正公告涵盖的全部年度。供应商新旧代码有时都返回重述后的数，原始值会被提前覆盖，即使没有冲突告警也要核对。参见[科达自控 2023 年的两个版本](../../.resources/default_data/supplement/financial/indicator/920932.json)。仅营业收入重述时，按[每股指标对账规则](../modules/factor_engine.md)检查原股本是否仍可用。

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
   .venv/bin/python -m unittest tests.test_financial_supplements tests.test_free_cash_flow tests.test_financial_reconciliation tests.automation.test_financial_replay
   ```

3. 若已发布的因子、CNE5 风险数据、残差、标签或 DataBlock 受影响，确认直接依赖和滚动窗口，按存量产物冻结受影响范围。在连续维护配置中登记历史修复任务，保留稳定的任务 ID、阶段 ID 和数据修订标识，按项目规则持久化进度和回执。发布后对比修复前后输出，并抽查范围外日期。参见[连续维护配置](../../configs/automation/continuous.yaml)与[回放运行手册](../../configs/automation/README.md#continuous-data-maintenance)。
