/* Local Watchdog status for Project Management. */
function mountArchiveWatchdogStatus(root, {api, language}) {
  let data, error = false, pending = false, sampled = -Infinity, lang = language;
  const expanded = new Set();
  const overview = document.createElement('div'), pause = document.createElement('section'), registry = document.createElement('div');
  const badge = document.createElement('span');
  badge.className = 'watchdog-preview-badge';
  badge.hidden = true;
  root.previousElementSibling?.querySelector('h2')?.append(badge);
  const pausing = mountArchiveWatchdogPause(pause, {api, language});
  root.append(overview, pause, registry);
  const tr = (zh, en) => lang === 'en' ? en : zh;
  const element = (tag, text) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
  };
  const date = value => Number.isFinite(value) ? new Date(value * 1000).toLocaleString(lang) : '';
  const sections = [
    {label:['项目运维','Project operations'], groups:[
      {key:'supervision', label:['调度与保护','Scheduling and safeguards'], entries:{
        watchdog:[['Watchdog 心跳','Watchdog heartbeat'],
          ['定期运行监督检查，记录心跳和本轮异常。','Run supervisory checks and record the heartbeat and any failures.']],
        deferred:[['延后任务协调','Deferred task coordination'],
          ['旧版调度用它补跑延后任务；新版由各任务的队列服务处理。','Replay deferred jobs in older installations. Current installations use a queue worker per task.']],
        task_lifecycle:[['任务生命周期检查','Task lifecycle check'],
          ['核对任务记录和已退出的进程，并报告意外终止。','Reconcile task records with exited processes and report unexpected termination.']],
        task_timeouts:[['任务超时检查','Task timeout check'],
          ['检查受管任务的时限，并按调度规则处理超时。','Enforce deadlines for managed tasks under the scheduler policy.']],
        systemd_unit_probe:[['常驻服务健康检查','Persistent service health check'],
          ['探测配置中登记的常驻系统服务，并记录异常。','Check configured persistent system services and record failures.']],
      }},
      {key:'updates', label:['系统更新与修复','System updates and repair'], entries:{
        git_auto_update:[['Git 自动更新','Automatic Git updates'],
          ['在允许时更新并核验代码，处理待执行的自动版本补丁。','Update and verify the checkout when admitted and apply pending automatic version patches.']],
        autofix:[['Autofix','Autofix'],
          ['执行已声明的专项修复并为每次尝试保存记录。','Run declared repair jobs and record each attempt.']],
      }},
      {key:'monitoring', label:['监控与通知','Monitoring and notifications'], entries:{
        remote_monitor:[['远端任务状态同步','Remote task status sync'],
          ['发布任务状态、日志和版本快照，供其他电脑查看。','Publish task status, logs and version snapshots for other computers.']],
        email_outbox:[['邮件队列与归档','Mail queue and archive'],
          ['重试待发邮件，投递调度通知并推进邮件归档。','Retry queued mail, deliver scheduler notifications and publish mail archives.']],
        task_monitor_cache:[['任务日志缓存','Task log cache'],
          ['预生成常用任务日志缓存，并清理已处理的恢复日志。','Warm task log caches and prune processed crash logs.']],
        cli_recovery:[['CLI 会话恢复','CLI session recovery'],
          ['检查已登记并允许自动恢复的终端会话。','Check registered terminal sessions that opted in to recovery.']],
      }},
    ]},
    {label:['业务任务','Business tasks'], groups:[
      {key:'data', label:['数据更新与维护','Data updates and maintenance'], entries:{
        daily_update:[['日更','Daily data update'],
          ['更新日常数据，按调度规则跳过已有成功记录的交易日。','Update daily data and skip trading dates with a qualifying successful run.']],
        daily_update_force:[['强制日更','Forced daily data update'],
          ['重新执行日更，即使目标交易日已有成功记录。','Run the daily update again even if the target date already has a successful run.']],
        announcement_update:[['公告下载','Exchange announcements'],
          ['刷新目标日公告并串行补抓未完成的交易所。','Refresh exchange announcements and retry unfinished partitions serially.']],
        storage_insights:[['存储盘点','Storage insights'],
          ['完成每日存储盘点并发布报告。','Scan project storage and publish the daily report.']],
        weekly_update:[['周更','Weekly data update'],
          ['执行每周数据更新流程。','Run the scheduled weekly data update.']],
        nightly_maintenance:[['夜间维护','Nightly maintenance'],
          ['在夜间窗口内继续行情回补和配置中的历史修复。','Continue market-data backfill and configured historical repairs in the nightly window.']],
        rcquant_sec_none:[['夜间数据维护（旧注册）','Nightly data maintenance (legacy)'],
          ['旧安装中的夜间维护入口，沿用其登记和运行记录。','Nightly maintenance entry used by older installations, with its existing run records.']],
        rcquant_sec_backfill:[['行情缺口回补','Market data backfill'],
          ['按配置的时段回补历史行情缺口。','Backfill historical market-data gaps within the configured window.']],
        continuous_maintenance:[['持续维护','Continuous data maintenance'],
          ['按持久进度执行历史数据修补，在安全断点让出资源并续跑。','Run historical data repairs from durable progress and yield at safe checkpoints.']],
      }},
      {key:'models', label:['模型运行','Model runs'], entries:{
        production_model_update:[['生产模型更新','Production model update'],
          ['核对到期的生产模型，在数据就绪后更新。','Check which production models are due and update them when their data is ready.']],
        idle_worklist:[['闲时训练与续训','Idle training and recovery'],
          ['按资源和调度条件处理训练、续训、因子序列验证和 RL 实验。','Dispatch training, recovery, factor sequence validation and RL experiments when resources and scheduling allow.']],
        rl_experiment:[['强化学习实验调度','RL experiment scheduling'],
          ['检查已登记的 RL 实验是否满足启动或续训条件。','Check whether registered RL experiments are eligible to start or resume.']],
      }},
      {key:'backup', label:['数据备份','Data backup'], entries:{
        baidu_backup:[['百度网盘备份','Baidu Netdisk backup'],
          ['按已安装配置备份数据与模型，并记录可核验的恢复点。','Back up data and models under the installed configuration and record verifiable recovery points.']],
      }},
    ]},
  ];
  const definitions = new Map(sections.flatMap(section =>
    section.groups.flatMap(group => Object.entries(group.entries))));
  const stemOf = unit => unit.replace(/\.(?:service|timer)$/, '');
  function identity(unit) {
    const stem = stemOf(unit);
    const id = stem.replace(/^learndl-(?:schedule-|lane-|aux-)?/, '').replaceAll('-', '_');
    return id === 'git_update' ? 'git_auto_update' : id;
  }
  function unitName(unit) {
    const stem = stemOf(unit);
    const entry = definitions.get(identity(unit));
    const label = entry ? tr(...entry[0]) : stem;
    return stem.startsWith('learndl-lane-') ? label + tr('队列',' queue') : label;
  }
  function registrationRole(row) {
    if (row.unit.startsWith('learndl-schedule-')) return tr('定时登记','Calendar registration');
    if (row.unit.startsWith('learndl-lane-')) return tr('队列执行','Queue worker');
    return row.monitored ? tr('健康监控','Health monitored') : tr('注册服务','Registered service');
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
  function jobState(job) {
    return !job.enabled ? tr('已禁用','Disabled') : job.failed ? tr('上次执行报错','Last check reported an error')
      : job.finished_at ? tr('上次检查正常完成','Last check completed') : tr('已启用，尚无执行记录','Enabled, no runs recorded');
  }
  function expandable(key, caption) {
    const details = element('details');
    details.dataset.watchdogKey = key;
    details.open = expanded.has(key);
    details.append(caption);
    return details;
  }
  function entryRow(key, [label, purpose], records) {
    const item = element('li');
    const caption = element('summary');
    caption.append(element('strong',tr(...label)));
    const details = expandable('entry:' + key, caption);
    const statuses = element('ul');
    const preview = !data.server;
    caption.title = records.map(({service, job}) => service?.unit ?? job.name).join(' · ');
    if (preview) caption.append(element('small', tr('仅在服务器运行','Runs on the server')));
    for (const {service, job} of records) {
      const role = service ? registrationRole(service) : tr('Watchdog 内部检查','Watchdog check');
      const status = service ? serviceState(service) : jobState(job);
      const line = element('li');
      line.append(element('span', preview ? role : role + ' · ' + status),
        element('small', service ? service.unit : job.name));
      if (service?.timer) line.append(element('small', preview ? service.timer : service.timer + ' · ' + timerState(service)));
      if (service?.last_exit) line.append(element('small', tr('上次退出','Last exit') + ' · ' + service.last_exit));
      if (job?.interval) line.append(element('small', tr('检查间隔','Check interval') + ' · ' + job.interval + tr(' 秒',' seconds')));
      if (job?.finished_at) line.append(element('small', date(job.finished_at)));
      statuses.append(line);
      if (preview) continue;
      if (records.length > 1) {
        caption.append(element('small', role + ' · ' + status));
      } else {
        caption.append(element('small', status));
      }
    }
    details.append(statuses);
    item.append(details, element('p',tr(...purpose)));
    return item;
  }
  function group(id, label, items) {
    const details = expandable('group:' + id, element('summary', label + ' · ' + items.length));
    const list = element('ul');
    list.className = 'watchdog-entries';
    list.append(...items);
    details.append(list);
    return details;
  }
  function registered() {
    const services = data.services ?? [], jobs = data.jobs ?? [];
    if (!services.length && !jobs.length) {
      return data.registry_readable ? [element('p',tr('暂无已登记的服务或检查。','No registered services or checks were found.'))] : [];
    }
    const index = new Map(), other = [];
    for (const [type, rows] of [['service',services],['job',jobs]]) {
      for (const row of rows) {
        const raw = row.unit ?? row.name, key = identity(raw);
        const record = {[type]:row};
        if (!definitions.has(key) || (row.unit && !row.unit.startsWith('learndl-'))) {
          const description = row.monitored ? ['按服务器配置监控此服务的健康状态。','Monitor this service under the server configuration.']
            : ['按服务器登记显示运行状态。','Show execution status from the server registration.'];
          other.push(entryRow(type + ':' + raw, [[raw,raw],description], [record]));
          continue;
        }
        if (!index.has(key)) index.set(key, []);
        index.get(key).push(record);
      }
    }
    const counts = tr(services.length + ' 个注册服务 · ' + jobs.length + ' 项内部检查',
      services.length + ' registered services · ' + jobs.length + ' internal checks');
    const content = [element('p', counts)];
    for (const section of sections) {
      const box = element('section');
      for (const {key,label,entries} of section.groups) {
        const items = Object.entries(entries).filter(([id]) => index.has(id)).map(([id,description]) => {
          const records = index.get(id);
          records.sort((a, b) => Number(Boolean(b.service?.unit.startsWith('learndl-schedule-')))
            - Number(Boolean(a.service?.unit.startsWith('learndl-schedule-'))));
          return entryRow(id, description, records);
        });
        if (items.length) box.append(group(key,tr(...label),items));
      }
      if (box.children.length) {
        box.prepend(element('h3', tr(...section.label)));
        content.push(box);
      }
    }
    if (other.length) content.push(group('other',tr('其他服务','Other services'),other));
    return content;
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
    badge.hidden = error || !data?.configuration_host;
    badge.textContent = tr('服务器配置预览','Server configuration preview');
    if (error || !data) {
      const text = error ? tr('Watchdog 状态暂不可用。','Watchdog status is temporarily unavailable.')
        : tr('正在读取 Watchdog 状态…','Loading Watchdog status…');
      const notice = element('p', text);
      notice.setAttribute('role','status');
      overview.replaceChildren(notice);
      registry.replaceChildren();
      return;
    }
    if (!data.server) {
      const box = element('section');
      box.className = 'watchdog-preview-source';
      const source = element('strong', tr('配置来源','Configuration source') + ' · ' + data.configuration_host);
      const note = element('p', data.registry_readable
        ? tr('本机未运行 Watchdog。这里可以查阅服务用途和登记方式。','Watchdog runs on the server. Browse service descriptions and registrations here.')
        : tr('暂无法读取服务器配置。','The server configuration is unavailable.'));
      const pending = element('p', tr('待安装与变更 · 请在服务器核对','Pending installation · Check on the server'));
      box.append(source, note, pending);
      overview.replaceChildren(box);
    } else {
      renderLiveOverview();
    }
    for (const details of registry.querySelectorAll('details[data-watchdog-key]')) {
      if (details.open) expanded.add(details.dataset.watchdogKey);
      else expanded.delete(details.dataset.watchdogKey);
    }
    registry.replaceChildren(...registered());
  }
  function renderLiveOverview() {
    const heartbeat = data.heartbeat_at;
    const state = !data.registry_readable ? tr('暂无法读取 Watchdog 的安装登记。','The Watchdog registration could not be read.')
      : !data.registered ? tr('本机尚未登记 Watchdog 服务。','Watchdog services have not been registered here.')
      : !heartbeat ? tr('已登记 Watchdog，尚无心跳记录。','Watchdog is registered, with no heartbeat recorded yet.')
      : data.heartbeat_stale ? tr('Watchdog 心跳已过期。','The Watchdog heartbeat is overdue.')
      : data.heartbeat_errors ? tr('Watchdog 正常报到，最近一次检查有任务报错。','Watchdog checked in recently, with errors in its last check.')
      : tr('Watchdog 最近一次检查按时完成。','Watchdog checked in on time.');
    const summary = element('p', state);
    if (heartbeat) summary.append(' ', tr('最近心跳','Last heartbeat'), ' · ', date(heartbeat));
    overview.replaceChildren(summary, installation(data.installation));
  }
  async function loadRegistry(force) {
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
  return {
    load: (force = true) => Promise.all([loadRegistry(force), pausing.load(force)]),
    display(value) { lang = value; render(); pausing.display(value); },
  };
}
