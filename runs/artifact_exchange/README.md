# Syncthing 研究结果投递与本机归档

服务器脚本发布完成的分析结果和生产文件，Mac 每 300 秒接收。Syncthing 负责跨网络传输，本模块负责快照、校验、落盘和清理。服务器保留原件，autofix 上下文跳过发布和接收。

已经完成一次 100 MiB 中国服务器 → 美国 Mac 传输及 SHA-256 校验。换网、休眠恢复和跨时段稳定性尚待验证。300 秒是本机归档轮询周期，不是跨境到达时限。

## 目录与协议

共享角色和容量限制由 [Config](../../src/shared/artifact_config.py) 解析。邮件生产者通过 [mail_notifications](../../src/proj/util/web/mail_notifications.py) 保存不可变 MIME、附件校验信息和 SMTP 回执。运维端 [mail_spool](../../src/ops/artifact_exchange/mail_spool.py) 处理待投递记录，沿用原通知 ID 和重试规则。实验归档归 [experiment_archives](../../src/ops/artifact_exchange/experiment_archives.py)，任务日志的分卷、读取和确认由 [src.ops.tasks](../../src/ops/tasks/) 管理，归档无需启动控制台。

两端共享 **`$HOME/workspace/Syncthing`**，Folder ID 为 `learndl-artifacts`，类型必须是 **Send & Receive**，文件版本保留关闭。

```text
~/workspace/Syncthing/artifact_exchange/
  production/<来源电脑>/<UTC时间>__<UUID>.transfer.zip
  models/<完整模型名称>/<UTC时间>__<UUID>.transfer.zip
  model_compare/<实验名称>/<UTC时间>__<UUID>.transfer.zip
  factor_sequence/<实验名称>/<UTC时间>__<UUID>.transfer.zip
  rl/<实验名称>/<UTC时间>__<UUID>.transfer.zip
  <自定义研究类型>/<实验名称>/<UTC时间>__<UUID>.transfer.zip
```

新包使用 schema v2，按产生结果的研究类型及实验合包，不再使用顶层 reports/tensorboard/optuna。研究类型是最多 48 位的小写字母、数字、下划线标识，字母开头；保留目录名不能作为类型。实验原名和电脑原名完整写入清单，路径中的特殊字符或超长名称转换时加哈希，避免重名。

本机目标：

```text
results/external/models/server/nn@modelAAA/<build>/
  results/                 # 模型分析报告
    tensorboard/<名称>.zip
    optuna/<名称>.zip
  html/<run_id>.html       # 显式训练或测试的运行记录
  logs/                    # property.jsonl、train.md 和 test.md
  build.json               # 文件校验、更新顺序和运行索引
```

其他研究也遵循 `results/external/<研究类型>/<来源电脑>/<实验名称>/<批次>/`。没有产出的角色目录不创建。每个运行、每个实验一个包，包含各角色的成员大小和 SHA-256；一个任务有多个模型时分别发布。同一批次声明的源路径、目标路径、来源身份及运行 ID 构成不可变发布身份；修改内容后必须使用新 run_id。重试复用已准备的快照。直接写入共享区的普通文件不会被消费，手工材料也请使用 publish CLI。

`source_host` 是发布端配置中的稳定电脑名，init 默认取当时主机名，可指定 `--source-host server`。不要跟随 Wi-Fi 的 DHCP 主机名修改它。旧配置未包含该字段时首次发布把主机名保存在私有 state/source_host.json，后续继续使用；建议显式补入配置。

模型测试将基础指标和详细分析保存为 `results/basic_test.tar` 和
`results/detailed_alpha_data.tar`，每张表对应一个 Feather 文件。模型包按常规
`results/` 成员投递；接收端将同名 XLSX 与 TAR 视为同一报告，按构建序号、包创建时间保留更新的一份；
同一个包同时含两种格式时优先 TAR。模型预览可以逐表查看。若预发布版接收器已丢弃较新工作簿，
从发布端原件使用新 run_id 重新投递，即可刷新本机构建和索引。

训练回调通过 [save_report](../../src/res/model/training/deferred_saves.py) 提交异步写入并跟踪完成状态。
[共享报告模块](../../src/shared/model_report.py) 提供同步读写和格式转换。

项目控制台从模型的 build.json 识别 TensorBoard／Optuna 产物。按模型查找并打开产物的步骤见[邮件档案和项目控制台](#9-邮件档案和项目控制台)。接收器兼容旧版 `reports/<类别>/` 路由和模型包的 `model/`、`model_training/` 路由，旧在途包也归入新归档目录。

默认每层 ZIP 解压限制为 4 GiB、50,000 成员，配置的 `max_bytes` / `max_files` 同时用于接收与面板导入，外层清单计入限制。需要更大产物时两端同步调整配置并检查磁盘空间。包内已登记的所有文件完整归档，不按扩展名二次过滤。

服务状态、不可变待发包、错误记录、接收回执和轮转日志位于项目 `.local_resources/artifact_exchange/`，不共享。原子发布使用共享根目录旁的临时目录；归档暂存位于目标文件系统。接收依次校验、落盘、记录回执、删除共享包，然后清理协议路径中的空实验目录和空类别目录；每轮也清理历史残留空目录。保留 artifact_exchange、共享根目录、符号链接及任何非空目录（包括含隐藏文件或同步临时文件的目录）。删除经 Syncthing 回传。服务器“published”只代表本地共享发布成功，不等于远端收到。进程中断可能重发同一个包，接收端幂等处理。

### 各类传递与增量恢复

| 共享内容 | 更新单位与恢复边界 |
| --- | --- |
| 生产组合账户 | 确认续算且已有接收回执的账户可发变化字节。首次、重跑、基线不明或增量收益不足时传完整账户，详见[生产交付](#生产权重预测和组合)。 |
| 预测、持仓、日期分区、权重 | 生产清单仅交付新增或版本有变化的文件。独立日期和权重可各自验收。稳定路径的分析报告和 YAML 配置可再传变化字节。 |
| 同一模型构建 | 先按构建和路径跳过内容相同的文件。累计训练和测试日志、反复更新的报告、配置、元数据、TensorBoard 与 Optuna 快照可再传变化字节。按运行单独归档的 HTML、紧凑指标、历史接纳及库存对账保留完整变更文件。 |
| 研究批次、模型比较、FactorSeq、RL、远程报告、邮件 | 按运行或通知身份幂等投递，重试沿用冻结包。每份归档可独立读取。未压缩的文本等成员用 ZIP 压缩，邮件归档中的交易 CSV 直接在本机交付。 |
| 任务中心与财务冲突档案 | 日志按代次和偏移传分卷，元数据按摘要更新。财务证据按序号封页压缩，接收端核验连续前缀。 |
| 服务器状态、GPU 与补丁进度 | 主机和补丁进度更新有界摘要，GPU 已完成日期单独归档，近期窗口单独更新。 |
| 远程操作、模型工单与回执 | 按请求身份与签名核验，SSH 补投沿用同一请求。保留完整命令与回执。 |
| 存储报告及手动历史导出 | 存储报告按主机更新独立 HTML。手动历史 TensorBoard 导出按批次保存独立 ZIP。 |

[成员增量](../../src/ops/artifact_exchange/member_delta.py)沿用 schema v2，清单保留完整文件路径、大小及 SHA-256。完整成员放在 `payload/`，变化成员放在 `delta/`，另列基线与增量摘要、增量大小。接收器核对 ZIP 和还原后总量限制，在私有目录逐字节重建并校验完整摘要，再交给原有生产安装或模型序号合并逻辑。旧包仍可接收，旧客户端遇到增量包会因路径不符保留原包，升级接收器后重试。

- 发送端按来源主机、构建和成员路径在私有 `state/member_delta` 保留最近基线。只有接收端已签收对应版本，且新旧文件均为 64 KiB 至 512 MiB、[变化字节编码](../../src/ops/artifact_exchange/binary_delta.py)至少节约约 10% 时才启用。接收端在 `runtime/production_receipts`、`runtime/model_receipts` 发布基线摘要。缺少回执或基线时使用完整成员。
- 若接收时本机基线缺失或不符，保留增量包并在 `runtime/member_delta/<来源>/<包 ID>/` 请求回补。日更生产对账、`sync-production` 或 `retry` 核对[原包回执](../../src/ops/artifact_exchange/delta_repair.py)后按缺失成员的摘要单独补发完整文件，避免取到后续新版本。接收器下一轮重试。数据损坏、摘要或容量不符时保留原包并报告错误。
- 收端完成原有落盘和私有回执后发布签收。发送端下一次对账或重试时回收对应补发件及待签收快照。超过 30 天的基线缓存可淘汰，待签收快照独立保留。无需阻塞日更或等候 Syncthing 传完。

## 1. 安装 Syncthing

### 中国 Ubuntu/Debian 服务器

以运行研究的普通用户登录，仅以下安装和服务管理步骤使用 sudo：

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl python3
sudo install -d -m 0755 /etc/apt/keyrings
sudo curl -fSL https://syncthing.net/release-key.gpg -o /etc/apt/keyrings/syncthing-archive-keyring.gpg
sudo chmod 0644 /etc/apt/keyrings/syncthing-archive-keyring.gpg
echo 'deb [signed-by=/etc/apt/keyrings/syncthing-archive-keyring.gpg] https://apt.syncthing.net/ syncthing stable-v2' | sudo tee /etc/apt/sources.list.d/syncthing.list
sudo apt-get update
sudo apt-get install -y syncthing
sudo systemctl enable --now "syncthing@$(id -un).service"
systemctl status "syncthing@$(id -un).service" --no-pager
syncthing device-id
```

只运行 Syncthing 服务；没有服务器投递定时任务。服务进程以普通用户运行。

### 美国 Mac

```bash
brew install syncthing
brew services start syncthing
syncthing device-id
open http://127.0.0.1:8384
```

如系统尚未安装 Homebrew，先按 https://brew.sh 的官方安装说明安装。为 GUI 设置用户名和密码，监听地址保留 localhost。安装来源：[官方 APT](https://apt.syncthing.net/)、[Homebrew](https://formulae.brew.sh/formula/syncthing)、[自动启动](https://docs.syncthing.net/users/autostart.html)。

## 2. 设备配对与正式共享

两端执行 `syncthing --version`，当前验证版本为 2.1.7。

新机器：交换 `syncthing device-id` 输出后，在每端执行一次：

```bash
ST_ARTIFACT_PEER_ID='对端的完整Device-ID'
syncthing cli config devices add --device-id "$ST_ARTIFACT_PEER_ID" --name Research-Peer
```

目前两台电脑已配对，跳过添加设备。测试共享 `learndl-connectivity-probe` 中的文件已确认双向删除，Mac 的测试共享配置和目录也已移除；服务器空目录及共享配置需在服务器端清理。以下 ID 来自本次实际配对；更换设备时重新读取。

服务器先设置：

```bash
ST_ARTIFACT_PEER_ID='P4QQS2A-3EHPYOJ-OCVRYIO-ND5RZXN-VLLAVXS-IKUIJML-TXQVYW7-CUCC6QU'
```

Mac 设置：

```bash
ST_ARTIFACT_PEER_ID='OEQGWUG-N76R3WV-FIZMTPK-3F3N7E4-W6YLVTJ-JUIWQZU-H4LY3C6-PJTQ6AM'
```

然后两端分别执行：

```bash
mkdir -p "$HOME/workspace/Syncthing/artifact_exchange"
syncthing cli config folders add --id learndl-artifacts --label Learndl-Artifacts --path "$HOME/workspace/Syncthing"
syncthing cli config folders learndl-artifacts type set sendreceive
syncthing cli config folders learndl-artifacts devices add --device-id "$ST_ARTIFACT_PEER_ID"
syncthing cli config options global-ann-enabled set true
syncthing cli config options relays-enabled set true
syncthing cli config options natenabled set true
syncthing cli config folders learndl-artifacts dump-json
syncthing cli show connections
```

添加命令仅执行一次；若已从 GUI 接受同一 Folder ID，核对路径/共享设备后跳过重复添加。**`natenabled` 没有连字符**。仅共享以上目录，不共享项目、配置目录或密钥。文件夹 `.stfolder` 由 Syncthing 创建，应用不伪造它。

双方无公网入站地址也可通过公共中继连接。保留默认发现及中继；不要为本功能开放 GUI 的 8384 端口。若已有 SSH，可用 `ssh -L 9999:127.0.0.1:8384 用户@服务器入口` 访问远端管理界面。直连通常使用 TCP/UDP 22000，中继以实际节点端口为准。参见[网络说明](https://docs.syncthing.net/users/firewall.html)及[中继说明](https://docs.syncthing.net/users/relaying.html)。

## 3. 配置应用角色

更新项目代码、使用已有项目虚拟环境。在**各自项目根目录**运行以下命令。Linux 和 macOS 上的核心 CLI 只依赖 Python 标准库，Windows 文件锁使用项目已有的 portalocker。

服务器：

```bash
.venv/bin/python -m src.ops.artifact_exchange init --role publisher --enable --source-host server
```

Mac：

```bash
.venv/bin/python -m src.ops.artifact_exchange init --role receiver --enable
```

`init` 不覆盖现有配置。已有文件时直接编辑 `.local_resources/artifact_exchange/config.json`。未创建配置或 `enabled=false` 时功能关闭，邮件路径维持原行为。路径必须是展开后的绝对路径；也支持 `~` 和环境变量。自定义配置用 CLI 的全局 `--config /absolute/config.json`，或脚本环境变量 `LEARNDL_ARTIFACT_CONFIG`。

```bash
.venv/bin/python -m src.ops.artifact_exchange doctor
```

确认角色、路径、enabled 和 folder_marker。不要在服务器设置 receiver；不要把 results 或私有 state 放入共享根目录。

### 从旧版投递代码升级

先将本次代码更新部署到两端；服务器尚未由本机远程更新，不能把本机验收当作服务器部署成功。已有正式共享和设备配对保持原样，不重复执行 folders add，也不重新迁移历史结果。

服务器已有 publisher 配置时，在服务器项目根目录执行一次，明确固定电脑名：

```bash
.venv/bin/python - <<'PYCONFIG'
import json
from src.shared.artifact_config import DEFAULT_CONFIG
from src.shared.file_ops import atomic_json
values = json.loads(DEFAULT_CONFIG.read_text())
assert values['role'] == 'publisher', '请先核对服务器角色'
values.setdefault('source_host', 'server')
atomic_json(DEFAULT_CONFIG, values)
print('source_host:', values['source_host'], 'enabled:', values['enabled'])
PYCONFIG
.venv/bin/python -m src.ops.artifact_exchange doctor
```

若配置不存在，使用上面的 publisher init 命令。更新后的下一次研究执行会使用新批次协议；旧待发快照仍可 retry，接收器兼容 v1。Mac 的 launchd 每次启动新的 Python 进程，无需改变五分钟周期。更新项目控制台的代码后，从控制台重启相应服务再刷新页面。

## 4. 首次手动验收

在服务器创建独立测试报告（目录位于项目外，原件保留）：

```bash
mkdir -p "$HOME/workspace/artifact-smoke-source"
printf 'artifact smoke test\n' > "$HOME/workspace/artifact-smoke-source/report.txt"
.venv/bin/python -m src.ops.artifact_exchange publish "$HOME/workspace/artifact-smoke-source" --task smoke --run-id smoke-001 --category custom --experiment smoke
```

等待 Syncthing 同步，在 Mac 执行：

```bash
.venv/bin/python -m src.ops.artifact_exchange receive --once
.venv/bin/python -m src.ops.artifact_exchange status
```

核对输出 target 下 `results/report.txt`、`source.json`；确认两端共享包最终删除，服务器源目录保留。重复发布同一身份不再产生副本。修改报告后使用 `--run-id smoke-002`。

TensorBoard 手动发布示例：

```bash
.venv/bin/python -m src.ops.artifact_exchange publish /absolute/model/snapshot/tensorboard --task training --run-id training-001 --kind tensorboard --category model_training --experiment nn@modelAAA --name modelAAA
```

Optuna 改为数据库路径及 `--kind optuna`，会使用 SQLite backup。每个研究目录应在写入器关闭、异步保存完成后发布。

## 5. Mac 每五分钟接收

```bash
.venv/bin/python -m src.ops.artifact_exchange service plan
.venv/bin/python -m src.ops.artifact_exchange service install
.venv/bin/python -m src.ops.artifact_exchange service status
```

LaunchAgent 为 `com.learndl.artifact-exchange`，固定当前解释器、项目和配置的绝对路径；登录执行一次，之后每 300 秒运行，有进程锁防重叠。电脑休眠期间不会主动唤醒，恢复后补收。更换虚拟环境或移动项目后重新 install。

接收日志：`.local_resources/artifact_exchange/receiver.log`，每份 2 MB，保留三份旧日志。上次结果在 `last_receive.json`，长期成功回执在 `received/`。

同一接收器处理 Task Center 的到期日志。研究、邮件和生产投递使用 `artifact_exchange/` 包，
存储日报原地读取 `persistent/storage_insights/`，远程任务输出从 `runtime/` 压缩至
`results/external/task_center/<来源主机>/`，接收索引留在私有状态目录。任务接收和清理状态分别记录为
`task_archived` 和 `task_released`。部署顺序和保留规则见
[Task Center 的远程任务同步](../../configs/automation/README.md#task-center-的远程任务同步)。

## 6. 研究脚本接口与邮件行为

```python
from pathlib import Path
from src.ops.artifact_exchange import ArtifactSpec
from src.ops.artifact_exchange.research import publish_safe

# 写盘与 writer.close() 完成之后；全部来源是绝对路径。
specs = [
    ArtifactSpec(Path('/absolute/model/results'), category='model_training',
                 experiment='nn@modelAAA'),
    ArtifactSpec(Path('/absolute/model/snapshot/tensorboard'), kind='tensorboard',
                 category='model_training', experiment='nn@modelAAA', name='training'),
    ArtifactSpec(Path('/absolute/study.sqlite3'), kind='optuna',
                 category='model_training', experiment='nn@modelAAA', name='search'),
]
records = publish_safe('train_models', 'unique-run-001', specs, status='success')
```

`publish_safe` 保证传输错误不掩盖研究异常。底层 `publish_artifacts` 提供同样的参数及可选 `config=`，适合 CLI 或需要自行处理异常的调用方。

`ArtifactSpec` 的字段：`source`、`kind`、`category`、`experiment`、`name`、`members`、`destination`、`run_id`。`kind` 是 reports/tensorboard/optuna；reports 表示普通结果文件，不产生 reports 中间目录。默认目标是 results/ 或同名实验角色目录；`destination` 可指定批次内的安全相对子目录。`members` 是相对 source 的明确文件清单；未指定时完整复制声明目录。每项可用 run_id 分开同一任务中的不同运行，否则继承发布调用的 run_id。重叠目标拒绝发布，不覆盖合并。

自定义脚本使用现有任务上下文：

```python
# 在现有 with AutoRunTask(...) as task: 内登记；任务退出等待异步保存后统一发布。
task.register_artifact(ArtifactSpec(
    Path('/absolute/completed-analysis'), category='custom_research',
    experiment='experiment_A', destination='results',
))
```

嵌套任务通过 contextvars 隔离登记。模型训练使用独立模型生命周期收集器：完整 rslt()、已关闭 TensorBoard、关联 Optuna 在模型锁内先生成不可变待发快照；在 AutoRunTask 内运行时，此时只准备，不写入共享目录。同一模型多次运行不会到任务末尾才复制已经改变的文件。正常恢复走相同出口，保存失败时不准备不完整快照。

只有模型自身 results/ 及调用者明确声明的分析目录全量复制，不扫描整个模型目录或项目 results。factor_sequence、RL 等仍按既有分析选择器排除权重、检查点、原始数据与恢复材料。它们登记的报告及实验载荷在同一批次归档；分析选择器仍采用明确的后缀/排除规则。新脚本应主动登记完整的纯分析目录，不能直接声明含权重的旧 bundle 或运行根目录。autofix 环境始终跳过。

AutoRunTask 的统一收尾顺序为：等待异步保存 → 发布已登记产物和已准备快照 → 通过任务 logger 输出一次投递数量汇总（prepared/published/skipped/failed），失败原因去重后最多展示三种，不逐包列出 ID、实验和目标路径 → 关闭 HTML/Markdown 日志捕获 → 发送结果邮件和任务邮件。这样投递结果包含在邮件日志中。因子验证、逐训练结果、RL 等内部邮件在任务内先排队，返回 queued 状态，到投递完成后才选择附件并发送；各自的持久化邮件状态/重试记录仍保留。独立调用、没有 AutoRunTask 的脚本维持立即投递后发邮件。

没有待投递产物、发布未启用、receiver 角色和 autofix 的正常跳过保持静默，也不在邮件正文重复提示。内部逐包投递记录仍保留；实际发布、失败、异步保存未完成，以及已准备包被阻止发送均计入任务汇总。邮件正文也仅展示汇总。

每日 resume_testing 沿用模型 full_name 和服务器 results 目录；每次调用仍产生独立 run_id，接收端在同一 `external/models/<host>/<experiment>/<build>/` 下按文件更新，沿用未变化的结果，并在 `build.json` 中记录投递的运行。模型权重保存在发布端。

快照准备中断后可以通过 CLI retry 发布；定时接收不负责服务器投递。投递失败使用 warning 记录，不加入研究任务的 error conclusions。

只有成功发布的对应分析附件才从当次邮件移除。HTML 执行报告和日志继续发送；RL 的分析交接记录会替代旧大 bundle 附件，原始 bundle 仍留服务器。发布失败保留邮件原行为，不改变任务业务状态。已准备的历史邮件重试记录不重写。

## 7. 0.7.4 之前的历史报告迁移

以下为旧版本操作记录。当前版本请使用第 12 节的版本补丁。

```bash
.venv/bin/python -m src.ops.artifact_exchange migrate-results plan
.venv/bin/python -m src.ops.artifact_exchange migrate-results apply
```

已有历史文件本次不重迁。新 schema v2 归档目录不允许被历史迁移命令搬走。

映射：model、gru_day_rtn → model_training；model_compare → model_compare；storage_reports → storage；coverage_diag → data_quality。归入 `results/reports/<类别>/legacy/<原目录>`，旧路径留下相对兼容链接。若已存在 `results/model_compare` → `reports/model_compare/legacy/model_compare` 的旧链接，新接收器只兼容这一精确的迁移目标，新批次通过原入口可见；不会移除链接或搬动旧文件。其他目标符号链接仍拒绝。RL、factor_sequence、nn_training_review、data_repairs 等运行目录保留。

apply 检查 lsof 打开的写句柄、最近五分钟写入、前后清单和校验和；状态不确定或目标冲突时跳过。仍须避免同时启动写报告的新任务。迁移记录在 state/migrations 下。回滚仅在内容未改变时允许：

```bash
.venv/bin/python -m src.ops.artifact_exchange migrate-results rollback
```

## 8. 故障恢复与卸载

- 服务器断网：发布仍可完成，Syncthing 后续传输；没有服务器网络等待任务。
- 共享 marker 缺失：发布保留不可变待发快照；修复 Syncthing 配置后执行 `retry`。
- 打包前失败：failures 记录原因；修复源文件后重新调用原发布命令。
- 损坏包、路径冲突、磁盘不足：接收记录错误，包保留，不覆盖用户修改。修复原因后再次 `receive --once`。
- 进程中断：重试相同身份，接收回执和来源清单防重复；不要手工删除 state 作为修复方式。
- `status` 可查看已发布、待发记录和最近接收结果；没有服务器收到远端成功回执的承诺。

```bash
.venv/bin/python -m src.ops.artifact_exchange retry
.venv/bin/python -m src.ops.artifact_exchange service uninstall
```

卸载接收任务保留数据、配置及回执。停止自动发布将服务器配置 `enabled` 改为 false。删除正式 Syncthing folder 配置前先确认没有未收取包。后续如需重新进行联网稳定性测试，请另建独立测试共享。

## 9. 邮件档案和项目控制台

更新两端代码后先用 `doctor` 核对角色、共享路径和固定的 `source_host`。本机继续使用现有接收任务。
CLI 或控制进程入口（8500）会启动并打开项目控制台（8505）。打开「邮件档案」时按需启动邮件服务（8506），
原邮件书签会跳转到该标签并保留运行筛选。邮件档案的警告可定位清单异常、邮件元数据异常或已登记文件缺失的批次。

从顶部打开「项目管理」，可以查看计算机状态，在「服务维护」下的「运行中的实例」启停和重启邮件、任务、模型和存储服务，并按类型查看 TensorBoard／Optuna 实例和数量上限。
从模型预览打开实验，关闭标签后后台服务仍运行。「项目管理」提供本机和服务器的版本与补丁信息。管理员可以在「服务维护」重启服务
或停止项目控制台及其受管服务，也可以在「运行日志」选择服务并读取日志。停止页提供重新打开项目控制台的链接。
受管实验批次重启依次处理子服务和项目控制台，结果显示在标签栏上方。

手机通过现有 Tailscale 私有入口访问。SSH 访问需要转发控制进程、项目控制台及所需的实验实例端口。
端口可通过对应的 `LEARNDL_*_PORT` 配置。访客可在浏览器中预览或下载邮件附件，标记和隐藏邮件，
并阅读 Markdown、表格、HTML、PDF 等模型产物。打开宿主机文件、模型管理及邮件批量操作需要本机管理员权限。
项目内置 PDF.js 阅读器支持翻页和缩放。更新后重启控制进程、项目控制台及正在运行的相关 worker。

- 项目通知在服务器 `email_outbox/.notifications/` 保存原始 EML、通知 ID 和留档附件。
  启用 artifact 发布时，现有 watchdog 邮件任务或独立 `email_outbox` worker 自动补投。
  开机通知随原有 systemd 服务发送。若服务运行的是安装到 `/usr/local/bin` 的独立脚本副本，
  服务器更新时用新版 `scripts/_miscellaneous/startup_notifier.py` 替换该副本，保留原服务的权限和环境配置。
- `ScriptTool` 原有邮件通知默认同步。脚本头部、装饰器或调用参数可以组合
  `email: false` 和 `mail_sync: true` 生成仅归档通知。`Skipped` 结果始终仅归档。
  [个人邮件发送规则](../../configs/automation/README.md#邮件归档与实际发送)只调整 SMTP 投递。
  只归档的通知同样保留 EML、正文、任务附件及交接前的原件，通知记录的 `smtp_status` 为 `disabled`。
  实际发送的邮件始终在服务器留档，
  `mail_sync: false` 关闭其 Syncthing 投递。已有档案继续使用原来的接收目录和控制台。
- 服务器更新后通过 `doctor` 核对 publisher 配置，再确认现有邮件 worker 正常运行。
  检查 watchdog 的 `jobs.email_outbox.stats.mail_archive` 或独立 worker 的
  `stats.mail_archive`。其中 `pending`、`oldest_pending` 和 `error` 对应待发数、最早待发时间和最近错误。
  在 `.notifications` 中用 `notification.json` 核对逻辑 ID，`published.json` 记录对应的包 ID。
  本机以接收回执和邮件档案页面为准。档案中的 SMTP 状态是打包时的快照，
  发送及重试进度以服务器发件账本为准。
- 档案含逻辑通知的 EML、正文、SMTP 附件与产物交接前的原附件。邮件及附件长期保留。
  归档只改变列表显示。删除进入本机应用回收站，恢复或彻底删除在该视图操作。
- 0.7.7 起，模型本地的 `logs/train.md` 和 `logs/test.md` 按实际运行阶段追加。
  接收机将变更文件合入同一 build，累计日志保存在 `results/external/models/<来源电脑>/<模型>/<build>/logs/`。
  从头训练会分配新的 build，恢复训练和测试沿用原 build。
- 显式训练、手动恢复训练和独立测试将本次模型 HTML 保存到 `logs/html/<run_id>.html`。
  下次模型运行或产物收集时，历史 `run_logs/html` 自动合入该目录；同名异内容保留带摘要后缀的历史副本。
  已有父任务完整 HTML 时不再重复附加模型 HTML 到邮件，但仍通过 artifact 归档。自动模型更新和
  `resume_testing` 仍可由父脚本保存一份任务 HTML，模型调用只写 Markdown。
  分析 callback 的报告作为独立结果打开。模型预览和「项目管理 → 服务维护」共用实验实例和上限。
- 模型预览和 CLI 的模型归档操作共用 `src/ops/model_management`。
  原有管理历史、移动和撤销日志继续从控制台状态目录读取，升级时保留该目录。
- 启用后可用一次正常的小型任务验收。确认本机能打开邮件的原始附件、按邮件关联
  找到模型运行章节，并从模型预览与「项目管理 → 服务维护」中的实例列表打开同一个 TensorBoard 或 Optuna 标签。

自动 Git 快进更新由新进程核对提交后、执行版本迁移前，优先将该次 Git 通知发布到 Syncthing 共享目录。
安装已是最新且无其他后续事项时只归档。需要发信时，SMTP 由原通知队列按同一投递 ID 独立重试。已提前留存的通知仅更新本机 SMTP 状态。
共享目录临时不可用时，已有的归档 worker 会重试。接收端的到达时间仍取决于 Syncthing 同步和导入周期。

### 日更 trading_ports 附件交付

在本机已有的接收器配置 `.local_resources/artifact_exchange/config.json` 中加入以下字段。
目标目录必须已存在。`trading_ports_mail_host` 填发布端的固定 `source_host`。
`trading_ports_mail_since` 可选，按 CSV 文件名中的交易日期过滤，包含起始日。

```json
{
  "trading_ports_mail_dir": "~/workspace/share/trading/gtja/trading_ports",
  "trading_ports_mail_host": "mengkjin-server",
  "trading_ports_mail_since": "20261210"
}
```

接收器每轮检查已落盘的成功 `daily_update` 邮件，并校验 `trading_ports.YYYYMMDD.csv`
附件。保留带日期的原文件名。同名附件以邮件创建时间较新的版本为准，内容变化时原子替换，
已有相同内容时直接登记。交付失败会写入 `receiver.log` 并在下一轮重试，邮件档案继续保留。
可用 `.venv/bin/python -m src.ops.artifact_exchange receive --once` 立即检查一次。
现有 Mac 接收任务每五分钟加载配置，无需重新安装。移除 `trading_ports_mail_dir` 可停止交付。

## 10. v0.8.0 首次升级

在旧版确认适用补丁已完成后，保存已安装的 LaunchAgent、配置和接收回执。在 Mac 接收端先停止接收触发，等待正在处理的批次结束。切换代码后用原配置和项目解释器重新安装服务。若此前没有安装接收服务，继续使用原手工入口即可。

```bash
.venv/bin/python -m src.ops.artifact_exchange service plan
.venv/bin/python -m src.ops.artifact_exchange service install
.venv/bin/python -m src.ops.artifact_exchange service status
```

确认 LaunchAgent 从原工作目录使用 `src.ops.artifact_exchange`，核对同一接收回执及首轮投递。接收端异常时保留现场，由操作员决定重试或成对恢复旧源码和 LaunchAgent。参阅[主机升级说明](../../configs/automation/README.md#从-v0733-迁移到远程科研契约)。

### 存储洞察日报

服务器的 `storage_insights` 每天北京时间 08:30 排队，取得日更执行锁后扫描并使用 publisher 配置生成静态存储日报。
每次执行都会尝试发布，固定文件为
`$HOME/workspace/Syncthing/persistent/storage_insights/<source_host>/latest.html`，其中目录名沿用发布器的安全主机名编码。
服务器保留最近两份报告和 SQLite 索引，仅同步 HTML，完整写好后原子替换。失败保留已同步的上一份，同日可重试。
部分目录不可读时报告显示部分统计及错误数量。
独立任务输出进入任务中心和邮件档案，不发实际邮件。日更只读最近两份报告的元数据和根目录索引，显示最近尝试、耗时、覆盖、错误、挂载、项目占用、增量及增长最多的五个一级目录，并查询实时磁盘余量。低于 10% 或快照早于最近的计划时间时提示。扫描和发布分别核对 `last_attempt.json` 和报告时间。

本机「项目控制台」中的「存储洞察」提供本机和服务器来源选择，记住上次选择。
服务器报告以扫描时间和已有目录明细为准，新版同步到达时点击“查看新版”切换。
打开子服务或切换来源不会自动扫描本机；本机扫描由页面按钮触发。发布端在页面点击重新扫描后，会把刚生成的报告通过同一发布流程强制覆盖到 `latest.html`，跳过当天已发布检查。
部署时按[调度说明](../../configs/automation/README.md)核对并安装新增日历任务。

### 生产权重、预测和组合

新增组合、交易或预测输出时，调用 [output_saved(path, result)](../../src/res/services/composition/outputs.py)，原样传入保存返回的布尔值或 Future。独立调用即时处理，`with batch_outputs()` 或 `@batch_outputs()` 在最外层退出时处理已保存的文件，包括后续业务步骤失败的情形。保存失败的文件不发布。任务内日志沿用当前任务，独立运行使用项目日志。

[生产发布](../../src/ops/artifact_exchange/production.py)维护路径白名单、版本匹配和交付回执。[主动同步](../../src/ops/artifact_exchange/production_sync.py)在日更或显式同步时先重试已准备的包，再盘点已批准模型及本地输出。

预测读取在内存中识别历史列名，缺日回退不产生新预测。单个本地文件的[显式修复](../../doc/workflows/training_run.md#prediction-reads-and-repairs)不触发交付。原始生产写入仍在最外层批次提交已完成的文件。FactorSeq 验证与训练邮件由[专用交付模块](../../src/ops/artifact_exchange/factor_sequence.py)按原回执发送。

生产投递使用 `artifact_exchange/production/<source_host>/`。模型在生产审批提交后
发布正式推理权重和加载所需的模型配置。预测、跟踪和回测持仓、模型因子组合、账户和
组合分析文件在保存完成后发布。日更会补发生产目录中尚未成功发布的版本。

Mac 接收器校验整包后按项目相对路径原子落盘，保留源文件生成时间。接收项目默认是
`results` 配置路径的父目录，也可通过 `production_root` 指定。同路径有多个版本时，
迟到的旧包不会覆盖更新的本机文件。接收回执位于私有状态目录，服务器保留原件。

核查日更生产包发布告警时，先看 `attempted` 标出的本次保存文件数和前 3 个项目相对路径。
锁忙会注明 `production-publish.lock` 或 `publish.lock`。失败的文件版本记录在发送端
私有 `production_attempts/`，日志给出回执路径及至多前三件的路径、修改时间和大小。
已经生成发送包时，回执也包含原包 ID 和 SHA-256。对账从已发布的发送清单查找原文件版本，
在 `production_recovered/<尝试号>/<补发包 ID>.json` 记录匹配结果。即使补发后进程退出，
下一轮对账仍可补写关联。按文件路径、修改时间、大小及已有摘要判定匹配。同路径较新版本另行对账。
用包 ID 对照发送端私有 `outbox/*/delivery.json` 清单与接收端私有
`received/<ID>.json`。新版生产回执的 `files` 保存包内各文件的项目相对路径、
源 `mtime_ns`、大小、SHA-256 及处理结果。`installed` 表示已安装，`identical` 表示
本机同版本同内容，`newer_local` 表示保留了更新的本机文件。最后一种仍需核对本机版本。
旧回执只含包级信息，逐文件核实须另查原始发送清单和本机文件。

- 模型权重落到 `models/{nn,boost}/<模型>/archive/<编号>/<日期>/<子模型>/`，
  加载配置落到对应模型的 `configs/`。
- 预测、跟踪持仓、模型组合和账户分别落到 `data/Export/` 下的
  `model_prediction/`、`trading_portfolio/`、`factor_model_port/`、`factor_model_account/`。
- 回测持仓、跟踪与回测报告及日更持仓 CSV 落到 `results/trade/` 的对应目录。

#### 生产账户与分析报告增量交付

模型组合、跟踪和回测账户仍按原路径保存完整 tar。仅当生产者明确续算并保留历史行，接收端已确认上版完整摘要，且发送端私有副本与该摘要一致时，才对该账户传递变化字节。按账户保留一份私有基线，接收端在共享目录 `runtime/production_receipts/<来源>/` 回传小型摘要。重建账户、同一批内先重建再续算、首次交付、升级前没有回执、漏发后的目录对账均传全量。已准备完成的包重试时仍发送原包。两版文件均须在 64 KiB 至 512 MiB 之间，增量达到完整文件的 90% 时自动改用全量。

同路径的生产分析报告（XLSX、PDF）和配置（YAML）也可在已确认基线上传递增量，保留完整文件校验。按日期独立落盘的预测与持仓仍按变化文件传递。

接收端在私有临时目录按新文件的字节顺序重组旧块和新增内容，校验整份长度及 SHA-256 后按原时间戳原子替换。因此末期覆盖、旧行删除或顺序改变均与服务器结果一致。基线缺失或不符时保留原账户和未签收包，向发送端请求该包冻结的完整内容。日更生产对账或下方命令处理请求。补齐后接收器自动重试，同版本冲突仍报错，迟到包不覆盖新文件。旧接收器无法将 `delta/` 中的成员误安装为完整账户。

先更新接收端，再部署发布端。生产权重只在受信任的 Syncthing 设备间共享。
需要立即补发当前生产目录时，在生产服务器运行
`.venv/bin/python -m src.ops.artifact_exchange sync-production`。

Since v0.7.23 model build packages also accept the five declared files under
`metadata/` (property.jsonl, schedule_source.json, lifecycle.yaml,
model_manifest.json and evaluation_manifest.json). The receiver maps historical
paths on delivery. The build fingerprint, sequence and run IDs still govern
deduplication. Per-run captures live under `logs/html/`. The receiver records each
normalized historical capture path in `build.json` under `layout_aliases`, so later
packets for an old path update its own file. Adoption keeps those routes. If the
two indexes disagree on a route, adoption stops before moving either build. Upgrade receivers before publishers. See the
[model layout runbook](https://github.com/mengkjin/learndl/blob/c13ef96f441f13bbb2740705302e7bba4b7370f7/scripts/.version_patch/README.md#model-layout-in-0723).

Model builds also deliver `metadata/hidden_sources.json`,
`metadata/hidden_node_inputs.json`, and `metadata/model_retirement.json` when present. These files travel with the
original build fingerprint and are retained in full model archives even when
snapshot caches are omitted. Update the receiver before publishing these
metadata files.

Compact training workbooks in `results/metrics/` travel in ordinary model-build
packages. The receiver indexes them at the same relative path, so Project Console
shows them under Results for the matching build. Full `snapshot/metrics_full/` files
remain on the source. TensorBoard and Optuna retain their experiment roles under
`results/`. See the [historical backfill](https://github.com/mengkjin/learndl/blob/c13ef96f441f13bbb2740705302e7bba4b7370f7/scripts/.version_patch/README.md#training-metrics-in-0728).

## 服务器模型管理工单

项目台「模型管理」分别显示本机可见性、服务器状态和自动更新资格。隐藏或恢复显示只影响
本机预览。旧版归档的接收副本在配对后的接收端工单巡检时迁回普通位置并保持隐藏。
若最后一个副本已迁回但索引尚未写完，下一次巡检会根据操作记录补齐回执和历史。
手工移动中断时由原操作入口恢复，接收端巡检等待该操作完成。
服务器操作由管理员在模型行或批量工具栏发起。确认后按构建分别投递，可在工单历史查看结果。
批量操作逐个执行，部分失败时只需处理失败项。改名、改编号和恢复另开工单。

| 操作 | 影响 | 确认 |
| --- | --- | --- |
| 停更、恢复自动更新 | 针对构建指纹，保留模型、手动训练与 worklist。恢复后按原候选规则重新检查 | 一次 |
| 完整归档 | 移出活动目录，保留完整快照，可恢复，恢复后默认停更 | 两次 |
| 作废 | 将活动模型或完整归档转成只供回顾的精简归档，不能恢复 | 三次，填写原因并输入「作废 模型全名」或「作废 N 个构建」 |
| 永久删除 | 作废满 7×24 小时后，只允许单个删除服务器包和本机研究副本 | 三次，填写原因并输入「删除 模型全名 指纹末8位」 |

自动更新状态、下游和大小来自服务器约每十分钟发布的签名清单。快照大小是压缩前的字节数。
未取得清单时以已确认的工单回执为准，其余状态待核实。执行条件由服务器重新检查。

### 配对和定时处理

在双方已启用的 Artifact Exchange 私有状态目录中，各创建权限为 `0600` 的
`model_ticket_peer.json`。填写相同的 `client`、`server` 和 `key`：
前两项与各自配置中的 `source_host` 完全一致，`key` 为同一随机 32 字节密钥
的十六进制字符串。可用 `openssl rand -hex 32` 生成一次。通过受信途径复制密钥，
配置文件放在私有目录，不放进 Syncthing 共享或 Git。接收端使用现有 receiver 角色，
服务器使用 publisher 角色。

在两台机器的项目目录中，用项目账户定期执行以下命令，例如每分钟由现有调度器
启动一次。服务器即使不打开浏览器也能执行工单。代码升级后下次调用读取新代码。

```sh
.venv/bin/python -m src.ops.model_management.ticket_service tick
```

如启用 SSH，在接收端的配对文件增加 `ssh_alias`，使用已验证服务器主机密钥的
OpenSSH 别名。为该别名使用专用密钥，在服务器限制该密钥只能执行下列命令。
将项目根目录设置为密钥受限命令的工作目录，使用完整的项目 Python 路径，
并用 OpenSSH 的 `restrict` 关闭转发等扩展能力。

```sh
.venv/bin/python -m src.ops.model_management.ticket_service ssh
```

SSH 入口只登记签名工单或返回已有回执，服务器的定时任务执行文件操作。
Syncthing 传输同一份带签名的请求和回执，任一路径可独立完成交付。
共享目录暂时无法写入时，服务器仍执行已收到的工单并保存回执，SSH 可直接取回。共享目录恢复后自动补投。双方轮换配对密钥后，排队的工单与已完成的回执使用新密钥签名，保留原工单号和完成时间。
网络恢复后会继续处理原工单号。私有状态中的工单、已完成回执和归档登记
应随服务器备份保留，特别是在重装或还原系统时。

### 归档和恢复

两端先升级到支持作废和删除回执的版本再开放操作。旧版未执行的精简归档请求需重新按作废流程确认。
生产登记阻止服务器操作。归档、改名、作废和删除还检查训练清单、固定的构建指纹及活动下游。
项目台和工单服务共用[实验进程发现逻辑](../../src/ops/experiment_instances.py)和操作锁。
正在使用的实验需先停止。训练或测试锁占用时工单等待，停更不会中断正在运行的任务。
服务器发现构建已变化、目标被占用或依赖无法核实时拒绝操作。

`models/archive/build_packages/` 按模型名、build 和指纹分包。完整归档恢复时校验清单并保留原包。
作废保留权重、配置、元数据、日志和报告，移除整个 `snapshot/` 和同指纹的旧完整包。
旧版模型与评估清单转入 `metadata/`，旧排期备份转入 `metadata/schedules/`。同名内容冲突时停止，
保留原件。作废后重现需新建构建、重新训练和测试。

归档中断后沿用原工单和暂存的原件，同名新建的构建不受影响。作废时本机仍可查看历史产物。
永久删除按服务器 UTC 时间判定冷静期。接收端核验成功回执后清理对应主机、指纹的副本，
副本被占用时继续等待。保留删除凭据防止迟到的包重建副本。保留任务、邮件、工单和审计记录。

### 模型最终验收与一次性历史补投

生产修复和生命周期提升在写入最终验收状态后，使用原运行 ID 冻结研究包。接收端以构建指纹、
包收据和文件摘要确认最终状态。模型日志、数值报告和实验包沿用同一构建发布序号。

从接收端导出实际归档清单，将生成的 JSON 传给发布服务器。清单含构建指纹、相对路径和摘要。

```bash
.venv/bin/python -m src.ops.artifact_exchange.model_reconcile inventory SOURCE_HOST receiver.json
.venv/bin/python -m src.ops.artifact_exchange.model_reconcile stage receiver.json
```

第一条在接收端执行，第二条在发布服务器执行。连续维护的 `model_archive_reconcile` 任务据清单冻结
范围，在源模型锁内比对并投递差异。这个步骤可以从已写入的构建收据继续；源目录移动后按已冻结的构建
指纹定位。将发布端
`PATH.lc_machine / model_archive_reconcile_v1 / published.json` 传回接收端，等接收任务处理后验证：

```bash
.venv/bin/python -m src.ops.artifact_exchange.model_reconcile verify published.json
```

核对接收收据、索引中的包及序号和本机文件摘要。源端无可投递文件的构建无补包；后续正常更新覆盖的文件按
较新序号验收。已被迁移到兼容路径且内容相同的 HTML 不重复发送。历史补投首次建立的本机构建保持
`unknown`，收到真实运行记录后才更新状态。
