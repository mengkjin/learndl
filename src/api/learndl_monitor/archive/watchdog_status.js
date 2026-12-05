/* Local Watchdog status for Project Management. */
function mountArchiveWatchdogStatus(root, {api, language}) {
  let data, error = false, pending = false, sampled = -Infinity, lang = language;
  const expanded = new Set();
  const tr = (zh, en) => lang === 'en' ? en : zh;
  const element = (tag, text) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
  };
  const date = value => Number.isFinite(value) ? new Date(value * 1000).toLocaleString(lang) : '';
  const names = {
    watchdog:['Watchdog 心跳','Watchdog heartbeat'],
    git_update:['Git 自动更新','Automatic Git updates'],
    git_auto_update:['Git 自动更新','Automatic Git updates'],
    idle_worklist:['闲时训练与续训','Idle training and recovery'],
    rl_experiment:['强化学习实验调度','RL experiment scheduling'],
    autofix:['项目修复任务','Project repair jobs'],
    deferred:['补跑延后任务','Deferred scheduled tasks'],
    task_lifecycle:['任务生命周期检查','Task lifecycle check'],
    task_timeouts:['任务超时检查','Task timeout check'],
    systemd_unit_probe:['服务健康检查','Service health check'],
    remote_monitor:['远端任务状态同步','Remote task status sync'],
    task_monitor_cache:['任务日志缓存','Task log cache'],
    cli_recovery:['CLI 会话恢复','CLI session recovery'],
    email_outbox:['邮件队列与归档','Mail queue and archive'],
    baidu_backup:['百度网盘备份','Baidu Netdisk backup'],
    continuous_maintenance:['持续数据维护','Continuous data maintenance'],
    nightly_maintenance:['夜间维护','Nightly maintenance'],
    rcquant_sec_none:['夜间数据维护','Nightly data maintenance'],
    rcquant_sec_backfill:['行情缺口回补','Market data backfill'],
    daily_update:['每日数据更新','Daily data update'],
    daily_update_force:['强制每日数据更新','Forced daily data update'],
    weekly_update:['每周数据更新','Weekly data update'],
    production_model_update:['生产模型更新','Production model update'],
  };
  function unitName(unit) {
    const stem = unit.replace(/\.(?:service|timer)$/, '');
    const id = stem.replace(/^learndl-(?:schedule-|lane-|aux-)?/, '').replaceAll('-', '_');
    const label = Object.hasOwn(names, id) ? tr(...names[id]) : stem;
    return stem.startsWith('learndl-lane-') ? label + tr('调度队列',' queue') : label;
  }
  function serviceState(row) {
    if (row.state === 'not-found') return tr('系统未找到该服务','Service missing from systemd');
    if (['active','activating','reloading'].includes(row.state)) return tr('正在运行','Running');
    if (row.state === 'deactivating') return tr('正在停止','Stopping');
    if (row.state === 'failed' || (row.result && row.result !== 'success')) {
      return row.result === 'timeout' ? tr('上次执行超时','Last run timed out') : tr('上次执行失败','Last run failed');
    }
    if (row.last_exit && row.result === 'success') return tr('上次进程正常退出','Last process exited normally');
    if (row.state === 'inactive') return row.timer ? tr('目前空闲，尚无退出记录','Idle, no completion recorded')
      : tr('目前未运行','Currently inactive');
    return tr('暂无法读取执行状态','Execution status unavailable');
  }
  function timerState(row) {
    if (!row.timer) return '';
    if (row.timer_state === 'not-found') return tr('系统未找到定时器','Timer missing from systemd');
    if (row.timer_enabled === 'disabled') return tr('定时器已禁用','Timer disabled');
    if (row.timer_state === 'active') return tr('定时器已启动','Timer active');
    if (row.timer_state === 'failed') return tr('定时器故障','Timer failed');
    if (row.timer_state === 'inactive') return tr('定时器未启动','Timer inactive');
    return tr('暂无法读取定时器状态','Timer status unavailable');
  }
  function row(label, detail, key = '') {
    const item = element('li'), title = element('strong', label);
    if (key) title.title = key;
    item.append(title, element('small', detail));
    return item;
  }
  function group(id, label, items) {
    const details = element('details');
    details.open = expanded.has(id);
    details.addEventListener('toggle', () => {
      if (details.open) expanded.add(id);
      else expanded.delete(id);
    });
    const list = element('ul');
    list.append(...items);
    details.append(element('summary', label + ' · ' + items.length), list);
    return details;
  }
  function installation(value) {
    const section = element('section');
    section.append(element('h3', tr('待安装与变更','Pending installation')));
    const phases = {
      registering:['正在登记安装请求','Registering an installation request'],
      waiting:['安装请求已排队，等待空闲','Installation is queued and waiting for an idle window'],
      draining:['正在等待运行中的任务结束','Waiting for running tasks to finish'],
      installing:['正在安装','Installation is in progress'],
      repair_required:['安装需要人工修复','Installation needs operator recovery'],
      success:['最近一次安装已完成','The last installation completed'],
      failed:['最近一次安装失败','The last installation failed'],
      cancelled:['最近一次安装已取消或过期','The last installation was cancelled or expired'],
      unavailable:['暂无法读取安装请求','Installation request status is unavailable'],
    };
    const phase = Object.hasOwn(phases, value.phase) ? tr(...phases[value.phase]) : tr('当前没有排队的安装请求','No installation request is queued');
    section.append(element('p', phase + tr('。','.')));
    if (!value.checked) {
      section.append(element('p', tr('暂无法核对安装差异。','Could not check for installation differences.')));
    } else if (!value.changes.length) {
      section.append(element('p', tr('未发现待安装或更新的服务。','No service installation or update is required.')));
    } else {
      const actions = {
        add:['待安装','Install'], update:['待更新','Update'], remove:['待移除','Remove'],
        timer_state:['调整定时器状态','Adjust the timer state'],
        check_timer:['定时器状态待核对','Timer state needs verification'],
        publish_config:['发布新的调度配置','Publish updated scheduling settings'],
        repair_copy:['修复已安装的运行文件','Repair installed runtime files'],
        verify_protocol:['核对安装协议与受保护文件','Verify the installation protocol and protected files'],
        record_installation:['更新安装登记','Update the installation record'],
        resolve_conflicts:['解决调度配置冲突','Resolve scheduling conflicts'],
        install:['更新桌面或调度入口','Update a desktop or scheduling entry'],
      };
      const list = element('ul');
      for (const {name, action} of value.changes) {
        const label = Object.hasOwn(actions, action) ? tr(...actions[action]) : tr('核对安装变更','Review the installation change');
        list.append(element('li', name ? unitName(name) + ' · ' + label : label));
      }
      section.append(list);
    }
    return section;
  }
  function render() {
    if (error || !data || !data.server) {
      const text = error ? tr('Watchdog 状态暂不可用。','Watchdog status is temporarily unavailable.')
        : !data ? tr('正在读取 Watchdog 状态…','Loading Watchdog status…')
        : tr('请在服务器的项目管理页面查看 Watchdog 运行状态。','Open Project Management on the server to view Watchdog status.');
      const notice = element('p', text);
      notice.setAttribute('role','status');
      root.replaceChildren(notice);
      return;
    }
    const heartbeat = data.heartbeat_at;
    const state = !data.registry_readable ? tr('暂无法读取 Watchdog 的安装登记。','The Watchdog registration could not be read.')
      : !data.registered ? tr('本机尚未登记 Watchdog 服务。','Watchdog services have not been registered here.')
      : !heartbeat ? tr('已登记 Watchdog，尚无心跳记录。','Watchdog is registered, with no heartbeat recorded yet.')
      : data.heartbeat_stale ? tr('Watchdog 心跳已过期。','The Watchdog heartbeat is overdue.')
      : data.heartbeat_errors ? tr('Watchdog 正常报到，最近一次检查有任务报错。','Watchdog checked in recently, with errors in its last check.')
      : tr('Watchdog 最近一次检查按时完成。','Watchdog checked in on time.');
    const summary = element('p', state);
    if (heartbeat) summary.append(' ', tr('最近心跳','Last heartbeat'), ' · ', date(heartbeat));
    const content = [summary, installation(data.installation)];
    if (data.services?.length) {
      const services = data.services.map(service => row(unitName(service.unit), [
        service.monitored && tr('纳入健康监控','Health monitored'), serviceState(service), timerState(service),
        service.last_exit && tr('上次退出','Last exit') + ' · ' + service.last_exit,
      ].filter(Boolean).join(' · '), service.unit));
      content.push(group('services', tr('已登记的服务','Registered services'), services));
    } else if (data.registry_readable) {
      content.push(element('p', tr('暂无已登记的 systemd 服务。','No registered systemd services were found.')));
    }
    if (data.jobs?.length) {
      const jobs = data.jobs.map(job => row(unitName(job.name), [
        !job.enabled ? tr('已禁用','Disabled') : job.failed ? tr('上次执行报错','Last run reported an error')
          : job.finished_at ? tr('上次执行正常完成','Last run completed') : tr('已启用，尚无执行记录','Enabled, no runs recorded'),
        job.enabled && job.interval && tr('检查间隔','Interval') + ' · ' + job.interval + tr(' 秒',' seconds'),
        job.finished_at && date(job.finished_at),
      ].filter(Boolean).join(' · '), job.name));
      content.push(group('jobs', tr('Watchdog 内部检查','Watchdog checks'), jobs));
    }
    root.replaceChildren(...content);
  }
  async function load(force = true) {
    if (pending || (!force && performance.now() - sampled < 60000)) return;
    sampled = performance.now();
    pending = true;
    if (!data) render();
    try {
      data = await api('watchdog-status');
      error = false;
    } catch {
      error = true;
    } finally {
      pending = false;
      render();
    }
  }
  return {load, display(value) { lang = value; render(); }};
}
