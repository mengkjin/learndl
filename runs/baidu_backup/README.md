# 百度网盘滚动备份

服务器用数据库模型路径配置中的 `PATH.data` 和 `PATH.model`。备份状态和暂存包在 `PATH.runtime/baidu_backup`。Baidu OAuth 授权、SDK 桥接和云端提交记录都属于此子服务。生产目标应是一个已存在、专用的授权目录。

## 安装和授权

1. 在服务器上运行 `bash runs/install_schedules.sh plan --host mengkjin-server --diff`，按现有调度安装流程执行 `apply`，随后运行 `status`。安装会生成独立的 systemd service 和一分钟 timer，以及固定的 Python 归档入口。timer 启动后等待该服务器的本地启用标记。
2. 用实际运行备份的账户解析状态目录并安装固定版 Go 桥接。构建要求 Go 1.24+，SDK 的提交固定在本目录的 `go.mod`。Go 编译在备份服务和调度锁之外执行。

   ```bash
   cd ~/workspace/learndl
   backup_dir=$( .venv/bin/python -c 'from src.ops.scheduling.backup_service import state_dir; import sys; sys.stdout.write(str(state_dir()))' )
   (
     set -e
     cd runs/baidu_backup
     /snap/bin/go build -trimpath -o "$backup_dir/baidu-sdk.new" .
     mv "$backup_dir/baidu-sdk.new" "$backup_dir/baidu-sdk"
   )
   backup() {
     "$project_python" -I "$backup_dir/worker.pyz" --config "$backup_dir/worker.json" "$@"
   }
   project_python="$PWD/.venv/bin/python"
   ```

3. 将实际网盘路径写进 `$backup_dir/target`，例如 `/apps/我的应用/learndl`，然后为该专用目录授权。从 Ubuntu 桌面终端运行下方命令并在 Ubuntu 浏览器打开授权链接。通过 SSH 授权时，使用与登记回调一致的本地回环端口转发，并在发起 SSH 的电脑上打开链接。

   ```bash
   set +x
   read -rsp 'AppKey：' BAIDU_APP_KEY; echo
   read -rsp 'SecretKey：' BAIDU_SECRET_KEY; echo
   export BAIDU_APP_KEY BAIDU_SECRET_KEY
   export BAIDU_REDIRECT_URI='http://127.0.0.1:8787/oauth/callback'
   backup authorize
   unset BAIDU_APP_KEY BAIDU_SECRET_KEY
   backup preflight
   ```

   OAuth 凭证由 SDK 写入仅该用户可读的文件 `credential.json`，可跨 SSH 断开及重启复用。临近到期时重新授权。备份服务只读取令牌，AppKey 和 SecretKey 仅在授权 shell 中使用。若百度侧撤销未到期的授权，把旧凭证移出状态目录后再次运行授权。发现授权、目标路径、容量不足或传输错误时检查 `backup status` 和 `journalctl -u learndl-baidu-backup.service`。

## 验收和启用

- 先运行 `backup preview` 核对盘点容量和缺口。模型 `snapshot` 整体排除。必须使用训练工作流的元数据迁移将历史生命周期清单迁往模型 `metadata`，避免模型权重缺少可核对的证据。
- 数据根目录下的 `PATH.data/archive/` 仅供本机归档。预览、样本、首次扫描、追补、周更和重试均跳过整棵目录。其他层级的同名目录和模型权重 `archive` 仍按原规则备份。升级时，旧队列中尚未打包的归档文件跳过，已封包的事务按原清单完成。已登记的清单重试沿用原内容。新扫描完成时从新恢复点排除旧队列里的归档记录和缺口，历史云端恢复点保留。
- 迁入本机归档前，按上文安装流程更新独立的 `worker.pyz`，确认 `worker.json` 中的 `data` 指向实际数据根目录，旧服务进程已经退出。用已安装的 `backup preview --only data/archive` 检查 `excluded` 包含 `data/archive`，且 `files`、`source_bytes` 和 `gaps` 均为 0。空目录也会返回零计数，应同时核对安装预览无工作包漂移。
- 选择代表性数据目录与模型目录，用独立的 `sample` 账本和云端子目录验证。重复执行下方命令推进扫描、上传、核验和首次追补，直到 `backup status --sample` 显示 `idle`。每次使用相同的本地范围。

  业务目录正在重算时，可将试验配置中的 `data`、`models` 指向独立的合成样本目录，使用单独的状态目录和云端目标。记录输入大小、实际上传分片字节、归档传输耗时和恢复耗时，再逐文件对照 SHA-256。试验无需创建生产 `enabled` 标记。账本会校验目标目录、源目录、筛选路径和月份，换范围请新建试验账本及云端目标。

  ```bash
  backup tick --sample --only 'data/DataBase/数据集' --month 2026-11 --only 'models/nn/模型目录'
  backup list --sample
  backup restore --sample --to "$HOME/learndl-backup-smoke"
  ```

- 对照原文件核对恢复结果与预期范围，检查网盘配额并执行 `touch "$backup_dir/enabled"`。生产 timer 会在下一轮启动。初始化先收集扫描清单，上传稳定内容，再追补改动。之后周日 03:00 上海时间开始盘点。错过的周期在服务恢复后补一次。存在活跃或读不到的候选时，十分钟后重新观察。
- 临时暂停新一轮可使用 Watchdog Manager 的 **Pause Business Tasks**。已经开始的轮次继续运行。长期停用可移走 `enabled`，需要立即中止当前批次时可停止 `learndl-baidu-backup.service`。进度保存在 SQLite 中，恢复启用后会继续。保留目录中的状态库、上传会话和待核验包。参见 [Watchdog 暂停操作](../../configs/automation/README.md#临时暂停-watchdog-自动任务)。

安装新版 worker 后，备份轮次与数据回滚共用 `data-rollback.lock`。有未完成的回滚标记时暂停新轮次。跨越回滚的扫描先完成已冻结的传输，再重新盘点源目录。新的完整盘点完成前，不把回滚后的状态包绑定到旧盘点。安装前用 `bash runs/install_schedules.sh plan --diff` 核对 worker 归档和配置差异。

## 独立运行状态包

发布回执的本地文件含原始路径、清单和哈希，每份最多读取 64 MiB。状态包仅保存核对所需的批次标识、摘要、运行标识和构建指纹，索引记录合计上限为 4 MiB。超出预算时保留本地回执，核对报错和原始交付批次后再重试。

状态包收录版本补丁、持续维护、调度、任务结算和通用远程回执，以及当前回滚请求的证据、训练续跑票据、Worklist 请求、结算摘要、产物发布回执索引和模型工单记录。任务库的命令参数与退出详情在备份副本中清理。SQLite 通过在线备份取得一致性副本，封装前后复核文件、WAL 和登记范围。缺少的可选账本会记录在包内。回滚和训练能否续跑仍需隔离核对原件与断点。

清单最多 512 项时沿用格式 1。更大的清单使用格式 2，按文件名排序，每 256 个文件合成一卷，最多 512 卷，恢复时逐文件核对长度、路径和 SHA-256。归档和解压后内容各自仍受 64 MiB 上限约束，超限时本轮报错并保留原件。恢复端先更新到支持格式 2 的版本。新版仍可恢复格式 1。

`backup state-point --sample --at 42` 读取已完成盘点的序号、批次 ID 与清单 SHA-256。采集时填入同一组合。服务端持有 X25519 恢复公钥与 Ed25519 签名私钥，恢复私钥独立保管。发布机使用两份公钥验证密文签名和恢复点。密钥文件与包分别保管。实现使用项目已锁定的 [Cryptography HPKE](https://cryptography.io/en/49.0.0/hazmat/primitives/hpke/)。

```bash
backup state-point --sample --at 42
.venv/bin/python -m src.ops.launcher backup-state \
  --base-sequence 42 --base-id <批次ID> --base-sha256 <清单SHA256> \
  --recovery-public <恢复公钥文件> --signing-private <签名私钥文件>
backup state-publish --sample --at 42 --base-id <批次ID> --base-sha256 <清单SHA256> \
  --state-file <采集命令生成的密文路径> --recovery-public <恢复公钥文件> --signing-public <签名公钥文件>
backup state-list --sample --at 42
```

先用独立样本配置和合成账本演练。状态包先传密文，读回核验后才发布提交记录。重试同一个密文文件会继续核验同一对象。原有数据和模型清单使用各自的目录，照常用 `backup list` 和 `backup restore` 查找及恢复。正式目标的手动状态发布另有 `state-enabled` 开关。完成样本验收后，可在备份 worker 的私有状态目录按约定保存 `state-recovery.pub`、`state-signing.pub` 与 `state-signing.key`，最后启用 `state-enabled`。既有 worker 会在每个新的完整数据与模型盘点后生成配套状态包，并在同一恢复点上最多每日补存一次。状态采集与传输使用独立锁，写入前检查生产磁盘保留量。失败时保留待传文件并显示失败状态，随后使用同一密文继续核验。自动发布确认成功后清理本轮本地密文。异常中断遗留的无队列文件需按云端提交回执人工核对。安装预览会显示 worker 归档和配置差异。

## 隔离恢复状态包

先用 `backup state-list --sample --at 42` 选定候选包。核对来源主机、数据与模型恢复点和密文摘要后，在离线核对环境准备恢复私钥和独立核验后的签名公钥。

```bash
backup state-recover --sample --at 42 --state-sha256 <状态包SHA256> \
  --source-host <原source_host> --recovery-private <恢复私钥文件> \
  --signing-public <签名公钥文件> --to <新建或空的隔离目录>
```

使用 `--restore-base` 可同时从已绑定的同一恢复点下载数据和模型到候选目录。恢复前验证源主机、密文签名和数据模型清单。逐项校验后输出 `evidence/`、`state-manifest.json`、`recovery-report.json` 和 `recovery-hold.json`。报告区分已还原的文件、待核对的回滚事务、训练票据以及远程回执。该流程保持候选目录处于待核验状态，拒绝与现有生产检出、运行目录、数据或模型目录重叠。

### 预测复算核对

使用已验收模型和已归档的一个交易日预测作基准。在隔离候选中用相同输入、模型权重和预测列复算，并保存两份 CSV 或 Parquet。表包含 `date`、`secid` 与预测值。复算前登记绝对和相对容差。

```bash
.venv/bin/python -m src.ops.launcher backup-prediction-check \
  --reference <基准预测> --recovered <隔离复算结果> --date <YYYYMMDD> \
  --column value --absolute <绝对容差> --relative <相对容差> --report <新报告.json>
```

核对先比较证券列表、行数和缺失位置，再统计差异与误差超限数量。报告仅提供核对证据，调度保护继续由人工复核处理。

## 灾难恢复验收

- **已实现**。独立运行状态包与数据和模型恢复点关联，记录 Git 提交及可核对的业务修订。状态包通过 SQLite 在线备份采集一致性副本，加密后发布。恢复所用私钥独立保管。
- **离线验证通过**。使用合成账本与模拟网盘验证了快照、密文校验、重复发布、隔离恢复及预测差异核对。恢复保留人工放行，需核对未完成请求、过期工单、训练断点，以及模型已验收和产物交付的证据，避免重复执行。
- **实网验收延期**。计划中的大版本升级及相关重算完成后，再用真实百度网盘样本在隔离目录恢复。选一个已验收模型，使用同一交易日的原始输入和权重复算预测，记录结果差异、恢复缺口和耗时。完成这两项核验后再启用生产状态包备份。

## 恢复

`backup list`、`backup list --at 42 --path models/nn/模型目录` 可查询最近或指定序号的云端恢复点。使用 `backup restore --to /空目录` 恢复整库，可附 `--at` 和 `--path`。恢复在临时目录核验 ZIP、成员和完整文件 SHA-256 后交付到目标目录，恢复工具直接从百度云端重建索引。清单 `gaps` 显示延迟、读不到及旧版本无法捕获的路径。

首版在云端保留历史版本。批次最多 100 个归档包、20 GB 暂存、30 分钟打包，生产磁盘保留 5 GiB。普通大文件会分包并对恢复后的整个文件校验 SHA-256。同一个模型权重节点只有在整组适合同包且生命周期证据匹配时才发布。当前超过 2 GiB 的模型权重节点和超出暂存范围的活动 SQLite 库会记录缺口。所有决定都可在状态或恢复清单中查询。百度传输使用 HTTPS，云端归档和清单可直接读取。

扫描期间目录发生增删或改名时，该目录记入缺口，保留上次已提交的文件版本，后续扫描再确认删除。权重节点缺少有效的 `metadata/model_manifest.json` 或实际权重集合与摘要不一致时，整组进入缺口。若只改写一个权重文件，仍从头采集整组。缺失的权重仍在模型清单内时，恢复点保留上一完整节点；合法移除的成员与其余成员在同一批次更新。整个节点消失时，须确认模型已移除或节点登记已撤销。普通文件读取失败后，其余可读文件可继续备份。每个已接纳文件对应各自的采集时刻，跨目录的统一业务时点需要由重算任务完成后另行确认。
