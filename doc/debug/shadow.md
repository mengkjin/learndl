# 旁路观察和隔离试修

按[自动 Debug 计划](plan.md)在仓库根目录手动运行。只读本机已同步的材料。输出留在 `PATH.lc_machine / 'debug_knowledge' / 'phase2'`。不触发日报、业务重跑、网络请求、版本切换或发布。日志、案例、对照答案、试修副本和审查记录不入库。

## 2A 观察

```bash
.venv/bin/python -m src.ops.debug_knowledge replay
.venv/bin/python -m src.ops.debug_knowledge shadow --hours 24
.venv/bin/python -m src.ops.debug_knowledge shadow --since "$start" --hours 336
```

- `replay` 依赖第一阶段冻结的 `retest` 和 `simulation_01`，只复算原对照答卷和风险下限，写入 `replay.json`。旧题校准不能计入新盲测。旧有授权、L2 经验或高相似度均不能单独允许修改。
- `shadow` 接受 1 至 336 小时。以终态时间为准，按明确链接合并父子任务，组内保留不同尝试。读取本机 Task Center 同步日志、归档分段、维护快照和归档邮件。邮件和快照只辅助定位。禁止相加估算故障数。同步期间入口和父子关联可能不全，复看时需核对时间和身份。
- 连续观察时将 `start` 固定为带时区的 ISO 8601 起点。每次从同一起点重读，截止于采样时间与起点后 336 小时中的较早者。这样可以补到延迟同步的记录。计数用最近一次同起点的累计快照，跨批次按运行身份比较，不累加快照。单独的本机定时任务负责调用命令和到期停止，命令本身不注册调度。
- `runs.jsonl` 的 `launches` 按父子任务分别保留[启动证据](../modules/interactive_app.md)。`identity` 为 `launch` 表示版本和提交齐全且一致。另查 `dirty`，有改动时不能据提交号断言代码完全相同。缺失或冲突分别记为 `incomplete` 或 `conflict`，不从父任务补齐子任务。旧材料仅有明确日志时标记 `legacy_log`，否则为 `unknown`。汇总的版本和提交只统计任务，邮件与快照不作启动凭据。
- `observation/latest.json` 指向批次。按 UTC 时间保存 `runs.jsonl`、`groups.jsonl` 和 `summary.json`。检查心跳、缺段和失败记录缺失的版本与提交。不能用当前 HEAD 补填。单次任务输出按 16 MiB 限制读取，遇到缺段或过大保留缺口。缺少证据时同组只表示相似症状，保留每个运行标识。
- 核对任务、入口、范围、实际阻断、产物和恢复证据。检查成功日志中的警告以及失败后是否还有相同任务。部分规则只覆盖已知格式，未命中并不保证无故障。按[公告补抓](../workflows/daily_update.md#announcement-recovery)逐次核对回执和分区。按[PIT 手册](pit.md)另查披露版本及历史核销。暂不把任何观察自动写回案例库。

### 汇总与首判

- 先读 `summary.json`。用 `terminations` 看完整失败日志中最后异常对应的症状，用 `subjects` 看按业务范围汇总的线索。未找到可靠终止异常时仍待核。暂停、成功任务里的未解决分区照样跟踪。成功且日志完整时仅忽略精确匹配的训练启动行，继续检查其他告警。
- `subjects.jsonl` 以主机、业务、症状和范围关联重试、邮件与任务。范围包含分区与差集、业务日期或 PIT 键。核实公告补抓时按交易所与日期对照每次回执。无法定位的公告保留单次记录。每项保留原组及逐次来源、角色。邮件不计执行次数。相似线索不证明同因，不跨任务核销。回到 `groups.jsonl` 查具体来源、启动身份、候选变动和验收。输入有变化时单独复核。
- 缺股、等行换股、重复键均按 R3 核查。用原分区、重算及当天全集双向比对。日志中的 exits 表示重算缺原行，entries 表示旧分区缺重算行。差集方向不能证明该加行或删行。区分同次出现的持仓等待与实际终止异常。
- 固定起点下，`first.jsonl` 按每次运行首次进入观察的批次保存当时的分流、引用及修订号，只列当批新出现的运行。原始证据和完整判断留在对应批次，旧批次缺少经验库摘要时保留未知。后加的规则不能补造首判。当前组用 `first_revisions` 关联原判，空值表示当时无可对应判断。首判历史包含已消除的误报，不能用它累计故障数。
- `knowledge` 标识当批案例文件内容。相同运行证据和结论下，仅案例引用变化记为 `changes.hints_only`。新增运行看 `new_runs`，分组变化看 `added/revised/absent`。首次升级规则或修订计算方法会改变修订号，分组消失不证明已验收。
- `training_follow_up` 从本机每日归档未决项中提示涉及构建或测试的案例 ID。它辅助跨期排查，不计为本期命中，也不证明已恢复。按[训练验收](../workflows/training_run.md#训练故障修复后的验收)复核原工单。

### 独立对照

新批次的 `compare` 顶层按当前冻结判断对照，`first` 单列首次判断的精确修订对照。首判只比较症状组，运行级漏报仍在原批次按摘要核对。旧批次使用原格式。先冻结批次，再独立核对原始材料，包含无命中的成功、跳过和警告任务。将人工结果写到 `observation/human.jsonl`。每行一种记录。

- 症状组按原始 `revision` 填 `risk`（R0 至 R3）和 `route`（只读取证、仅建议方向、PIT 独立取证或可隔离试修）。同一修订只保留一条。证据或结论变化后重新核对。
- 对真实故障，另用运行记录的 `id` 填 `run`，并填原始 `digest` 和 `incident: true`。合并前按相同故障去重。同一任务内遗漏的次要故障仍需逐项核查。

使用 `.venv/bin/python -m src.ops.debug_knowledge compare "$batch"`，其中 `batch` 是原输出中的 UTC 批次名。检查配对数、风险低估、分流错误、不应试修和整次漏报。分母为零时不报告准确率。历史回看不能抵扣建议的 7 至 14 天前瞻观察。复核后仍需新样本，建议和实际操作分栏记录。

## 2B 隔离

按[每日确认归档](README.md#每日确认归档)分开检索。旁路的 `similar` 只提示已确认且验证过的参考，`leads` 保留排查线索，`avoid` 单列反例。自动提示须在标题、领域、关键词或现象中命中主题，手动搜索仍可按原因、验收条件和处理方法查询。相似命中不证明同因。旧快照保留原样。试修材料引用未分级、未确认、未验证或被否决方案时，`audit` 撤下候选。旧版离线演练记录保留，仅凭旧等级无法通过当前复核。

1. 只有同因、范围可比且至少 L2 的 R1 辅助输出才可进入隔离副本。先冻结原输入、失败复现、正常和边界样本、测试、调用链、性能与资源预算、可撤销范围。历史缩小样本只用于演练。生产写入、权限、竞速、锁、重试、验收语义或未知影响均不自动修。
2. 使用隔离目录和临时机器配置，禁用真实发送、调度和生产写入。修复者只改批准的方法。另由独立复核者用 Codex 原生审查完整差异、测试和依赖，先独立定级再与初判核对。对每项和整批运行同一验收，分别与正式版和上轮可用基线比较。重复运行[公告竞速反例](../../tests/data/test_debug_announcement_replay.py)并结合[实际补抓测试](../../tests/data/test_announcement_async_race.py)检查最终分区。测试反例不得入库。
3. 将材料放在 `trials/<name>/`，用 `.venv/bin/python -m src.ops.debug_knowledge audit "$name"` 只读核验。首次读取输出摘要指纹，独立复核完成后填入审查结果并重新运行。未通过返回 1。缺项、意见不一致或材料变更须撤下，保留失败记录。即使离线通过也无发布权限。

### 试修材料

- `assessment.json` 记录本机先例 `case`、修复者 `author`、初评 `impact` 和 `proposal`、布尔值 `same_cause/reproduced/reversible/acceptance`、相对路径 `path`、类和方法 `owner/method`、允许新增的调用 `allowed_calls`、需保留的输出方法名 `outputs`、允许改变的输出说明 `allowed_output` 及影响列表 `effects`。
- `before/` 和 `after/` 放相同目录结构的冻结源码及测试。另存 `evidence/`，包含基线、输入、验收约定、批次差异、测试结果、性能和资源原始凭据。静态比较仅检查提供的文件及部分语法变更。独立复核者仍须确认材料完整性和输出一致性。
- `review.json` 填 `digest/reviewer/risk/diff/dependencies/cumulative/effects/agreed`，`passed` 把逐项通过的[必要检查](../../src/ops/debug_knowledge/gates.py)映射到证据目录内对应非空文件。未通过项目不得填写。检查器不执行副本代码，无法验证复核人身份或证明凭据内容属实。风险按最高一项决定，复核资料变化时重新取证。

回归入口

```bash
.venv/bin/python -m unittest tests.automation.test_debug_shadow tests.automation.test_debug_knowledge tests.data.test_debug_announcement_replay tests.data.test_announcement_async_race
```
