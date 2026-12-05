# 百度网盘滚动备份

服务器用数据库模型路径配置中的 `PATH.data` 和 `PATH.model`。备份状态和暂存包在 `PATH.runtime/baidu_backup`。Baidu OAuth 授权、SDK 桥接和云端提交记录都属于此子服务。生产目标应是一个已存在、专用的授权目录。

## 安装和授权

1. 在服务器上运行 `bash runs/install_schedules.sh plan --host mengkjin-server --diff`，按现有调度安装流程执行 `apply`，随后运行 `status`。安装会生成独立的 systemd service 和一分钟 timer，以及固定的 Python 归档入口。timer 启动后等待该服务器的本地启用标记。
2. 用实际运行备份的账户解析状态目录并安装固定版 Go 桥接。构建要求 Go 1.24+，SDK 的提交固定在本目录的 `go.mod`。Go 编译在备份服务和调度锁之外执行。

   ```bash
   cd ~/workspace/learndl
   backup_dir=$( .venv/bin/python -c 'from src.automation.scheduling.backup_service import state_dir; import sys; sys.stdout.write(str(state_dir()))' )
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
- 选择代表性数据目录与模型目录，用独立的 `sample` 账本和云端子目录验证。重复执行下方命令推进扫描、上传、核验和首次追补，直到 `backup status --sample` 显示 `idle`。每次使用相同的本地范围。

  业务目录正在重算时，可将试验配置中的 `data`、`models` 指向独立的合成样本目录，使用单独的状态目录和云端目标。记录输入大小、实际上传分片字节、归档传输耗时和恢复耗时，再逐文件对照 SHA-256。试验无需创建生产 `enabled` 标记。账本会校验目标目录、源目录、筛选路径和月份，换范围请新建试验账本及云端目标。

  ```bash
  backup tick --sample --only 'data/DataBase/数据集' --month 2026-11 --only 'models/nn/模型目录'
  backup list --sample
  backup restore --sample --to "$HOME/learndl-backup-smoke"
  ```

- 对照原文件核对恢复结果与预期范围，检查网盘配额并执行 `touch "$backup_dir/enabled"`。生产 timer 会在下一轮启动。初始化先收集扫描清单，上传稳定内容，再追补改动。之后周日 03:00 上海时间开始盘点。错过的周期在服务恢复后补一次。存在活跃或读不到的候选时，十分钟后重新观察。
- 临时暂停新一轮可使用 Watchdog Manager 的 **Pause Business Tasks**。已经开始的轮次继续运行。长期停用可移走 `enabled`，需要立即中止当前批次时可停止 `learndl-baidu-backup.service`。进度保存在 SQLite 中，恢复启用后会继续。保留目录中的状态库、上传会话和待核验包。参见 [Watchdog 暂停操作](../../configs/automation/README.md#临时暂停-watchdog-自动任务)。

## 恢复

`backup list`、`backup list --at 42 --path models/nn/模型目录` 可查询最近或指定序号的云端恢复点。使用 `backup restore --to /空目录` 恢复整库，可附 `--at` 和 `--path`。恢复在临时目录核验 ZIP、成员和完整文件 SHA-256 后交付到目标目录，恢复工具直接从百度云端重建索引。清单 `gaps` 显示延迟、读不到及旧版本无法捕获的路径。

首版在云端保留历史版本。批次最多 100 个归档包、20 GB 暂存、30 分钟打包，生产磁盘保留 5 GiB。普通大文件会分包并对恢复后的整个文件校验 SHA-256。同一个模型权重节点只有在整组适合同包且生命周期证据匹配时才发布。当前超过 2 GiB 的模型权重节点和超出暂存范围的活动 SQLite 库会记录缺口。所有决定都可在状态或恢复清单中查询。百度传输使用 HTTPS，云端归档和清单可直接读取。

扫描期间目录发生增删或改名时，该目录记入缺口，保留上次已提交的文件版本，后续扫描再确认删除。权重节点缺少有效的 `metadata/model_manifest.json` 或实际权重集合与摘要不一致时，整组进入缺口。若只改写一个权重文件，仍从头采集整组。缺失的权重仍在模型清单内时，恢复点保留上一完整节点；合法移除的成员与其余成员在同一批次更新。整个节点消失时，须确认模型已移除或节点登记已撤销。普通文件读取失败后，其余可读文件可继续备份。每个已接纳文件对应各自的采集时刻，跨目录的统一业务时点需要由重算任务完成后另行确认。
