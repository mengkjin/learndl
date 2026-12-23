/* Read-only code and patch status for the local checkout and synced hosts. */
function mountArchiveProjectStatus(root, {api, language, overview, overviewHeading, compute, computeHeading, computeContent, remoteResearch, showTasks, showDetails}) {
  let data, localServer, error, pending, sampled = -Infinity, lang = language;
  const expanded = new Set();
  let selectedHost, remoteInspectHost;
  const inspections = new Map();
  const pendingHosts = new Set();
  const tr = (zh, en) => lang === 'en' ? en : zh;
  const element = (tag, text) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
  };
  let computeData, computeKey, computeRequest = 0, computeLoaded = 0, computeError = '', days = 1, uuid, interval;
  const age = seconds => Number.isFinite(seconds) ? (seconds / 3600).toFixed(2) + ' h' : '—';
  const number = (value, digits = 1) => Number.isFinite(value) ? value.toFixed(digits) : '—';
  const shanghai = value => new Date(value * 1000).toLocaleString(lang === 'en' ? 'en-GB' : 'zh-CN',
    {timeZone:'Asia/Shanghai', hour12:false, month:'2-digit', day:'2-digit', hour:'2-digit', minute:'2-digit'});
  const labels = {
    single:['单任务','One run'], shared:['多任务共享','Shared'], idle:['无计算进程','No compute process'],
    unknown:['归属未知','Unknown owner'], missing:['采样缺失','Missing observation'],
    driver_missing:['驱动探针未安装','Driver probe unavailable'],
    driver_timeout:['驱动探针超时','Driver probe timed out'], permission_denied:['设备读取权限不足','Device query permission denied'], driver_error:['驱动探针异常','Driver probe error'],
    device_missing:['设备未报告','Device not reported'], metrics_unavailable:['设备指标不可用','Metrics unavailable'],
    processes_unavailable:['进程查询不可用','Process query unavailable'],
    unverified_process:['进程身份未核实','Unverified process'], no_observation:['无连续观测','No continuous observation'],
    restart:['跨主机重启','Host restarted'], clock_change:['时钟变化','Clock changed'],
    load:['数据载入','Data loading'], fit:['训练','Training'], evaluate:['评估','Evaluation'], save:['保存','Saving'],
  };
  const nameOf = key => labels[key] ? tr(...labels[key]) : key;
  function useChart(trace) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 450 80');
    svg.setAttribute('width', '100%');
    svg.setAttribute('height', '80');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', tr('最近 15 分钟利用率','Utilization during the last 15 minutes'));
    const latest = computeData.sampled_at;
    let path = '', previous;
    for (const sample of trace) {
      if (!Number.isFinite(sample.utilization)) { previous = undefined; continue; }
      const x = Math.max(0, Math.min(450, (sample.at - latest + 900) / 2));
      const y = 78 - sample.utilization * .76;
      path += (previous != null && sample.at - previous <= 60 ? ' L ' : ' M ') + x + ' ' + y;
      previous = sample.at;
    }
    const line = document.createElementNS(svg.namespaceURI, 'path');
    line.setAttribute('d', path);
    line.setAttribute('fill', 'none');
    line.setAttribute('stroke', 'currentColor');
    line.setAttribute('stroke-width', '2');
    svg.append(line);
    return svg;
  }
  function renderCompute() {
    if (!compute) return;
    computeHeading.textContent = tr('GPU 算力','GPU Compute');
    if (!compute.open) return;
    const panel = element('div');
    const period = element('label', tr('时段 ','Period '));
    const ranges = element('select');
    for (const [count, zh, en] of [[1,'24 小时','24 hours'],[7,'7 天','7 days'],[30,'30 天','30 days']]) {
      const option = element('option', tr(zh,en));
      option.value = count;
      option.selected = count === days;
      ranges.append(option);
    }
    ranges.onchange = () => { days = Number(ranges.value); interval = undefined; loadCompute(true); };
    period.append(ranges);
    panel.append(period);
    if (computeError || !computeData || !Object.keys(computeData.devices || {}).length) {
      const status = element('p', computeError || (computeData?.error ? nameOf(computeData.error) : '') || (computeData
        ? tr('等待该服务器的 GPU 账本同步。','Waiting for GPU history from this server.')
        : tr('正在读取 GPU 账本…','Loading GPU history…')));
      status.setAttribute('role','status');
      panel.append(status);
      computeContent.replaceChildren(panel);
      return;
    }
    const device = element('label', tr('设备 ','Device '));
    const devices = element('select');
    uuid = computeData.device;
    for (const [key, index] of Object.entries(computeData.devices)) {
      const option = element('option', 'GPU ' + index + ' · ' + key.slice(-8));
      option.value = key;
      option.selected = key === uuid;
      devices.append(option);
    }
    devices.onchange = () => { uuid = devices.value; interval = undefined; loadCompute(true); };
    device.append(devices);
    panel.append(device);
    const rows = computeData.rows.filter(row => row.uuid === uuid && row.end - row.start < 86400);
    const span = computeData.end - computeData.start;
    const counts = {single:0,shared:0,idle:0,unknown:0,missing:0};
    let used = 0, low = 0, investigate = 0, peak = null;
    for (const row of rows) {
      for (const key of Object.keys(counts)) counts[key] += row.seconds[key];
      used += row.utilization_seconds;
      low += row.low_seconds;
      investigate += row.investigate_seconds;
      if (row.peak_mib != null) peak = Math.max(peak ?? 0, row.peak_mib);
    }
    const covered = counts.single + counts.shared + counts.idle + counts.unknown;
    counts.missing = Math.max(0, span - covered);
    const fields = element('dl');
    const field = (key, value) => fields.append(element('dt', key), element('dd', value));
    field(tr('采样覆盖','Coverage'), number(span ? covered / span * 100 : 0) + '%');
    field(tr('加权利用率','Weighted utilization'), covered ? number(used / covered) + '%' : '—');
    field(tr('显存峰值','Peak VRAM'), peak == null ? '—' : number(peak, 0) + ' MiB');
    for (const [key, seconds] of Object.entries(counts)) field(nameOf(key), age(seconds));
    field(tr('持续低利用率','Sustained low utilization'), age(low));
    field(tr('待排查','Needs investigation'), age(investigate));
    const fresh = Number.isFinite(computeData.sampled_at);
    if (fresh) field(tr('最近采样（上海）','Latest sample (Shanghai)'), shanghai(computeData.sampled_at));
    if (computeData.error) field(tr('最近采样状态','Latest observation status'), nameOf(computeData.error));
    panel.append(fields);
    const trace = computeData.trace.filter(point => point.uuid === uuid);
    if (trace.length) {
      panel.append(element('h3', tr('最近 15 分钟利用率','Utilization during the last 15 minutes')), useChart(trace));
    }
    if (rows.length) {
      const details = element('label', tr('查看小时（上海） ','Inspect hour (Shanghai) '));
      const select = element('select');
      const reversed = [...rows].reverse();
      if (!rows.some(row => row.start === interval)) interval = reversed[0].start;
      for (const row of reversed) {
        const option = element('option', shanghai(row.start) + ' · ' + shanghai(row.end));
        option.value = row.start;
        option.selected = row.start === interval;
        select.append(option);
      }
      select.onchange = () => { interval = Number(select.value); renderCompute(); };
      details.append(select);
      panel.append(details);
      const row = rows.find(item => item.start === interval);
      const breakdown = element('dl');
      for (const [key, value] of Object.entries({...row.seconds, ...row.reasons, ...row.stage_seconds})) {
        if (value) breakdown.append(element('dt', nameOf(key)), element('dd', age(value)));
      }
      for (const [key, value] of Object.entries(row.run_seconds)) {
        breakdown.append(element('dt', tr('运行 ','Run ') + key), element('dd', age(value)));
      }
      panel.append(breakdown);
    }
    computeContent.replaceChildren(panel);
  }
  async function loadCompute(force = false) {
    if (!compute?.open || !selectedHost || compute.closest('[hidden]')) return;
    const key = selectedHost + ':' + days + ':' + (uuid ?? '');
    if (!force && key === computeKey && performance.now() - computeLoaded < 30000) return;
    if (key !== computeKey) computeData = undefined;
    computeLoaded = performance.now();
    computeKey = key;
    const request = ++computeRequest;
    computeError = '';
    if (!computeData) renderCompute();
    try {
      const query = new URLSearchParams({host:selectedHost,days});
      if (uuid) query.set('device', uuid);
      const value = await api('gpu-history?' + query);
      if (request === computeRequest) {
        computeData = value;
        computeKey = selectedHost + ':' + days + ':' + (value.device ?? '');
      }
    } catch (_) {
      if (request === computeRequest) computeError = tr('GPU 账本暂不可用。','GPU history is unavailable.');
    } finally {
      if (request === computeRequest) renderCompute();
    }
  }
  if (compute) {
    compute.addEventListener('toggle', () => { if (compute.open) loadCompute(true); });
    renderCompute();
  }
  const date = value => {
    const time = new Date(value * 1000);
    return Number.isFinite(value) && Number.isFinite(time.valueOf())
      ? time.toLocaleString(lang === 'zh' ? 'zh-CN' : 'en-US') : '—';
  };
  function hostCard({host, local, stale, version}) {
    const card = element('section'), header = element('header');
    const role = local ? (localServer ? tr('本机服务器','Local server') : tr('本机','Local computer')) : tr('服务器','Server');
    const heading = element('h3', role + ' · ' + host);
    header.append(heading);
    if (stale) header.append(element('small', tr('同步状态过期', 'Stale snapshot')));
    const fields = element('dl');
    const field = (label, value) => fields.append(element('dt', label), element('dd', value ?? '—'));
    const git = version.git || {};
    field(tr('项目代码版本','Project code version'), version.full_version ?? version.target);
    field(tr('Git 分支','Git branch'), git.revision ? (git.branch ?? tr('分离 HEAD','Detached HEAD')) : null);
    field(tr('Git 提交','Git commit'), git.revision?.slice(0,12));
    if (git.revision) fields.lastChild.title = git.revision;
    if (git.summary) field(tr('提交说明','Commit subject'), git.summary);
    field(tr('提交时间','Commit time'), date(git.commit_at));
    field(tr('检出更新时间','Checkout updated'), date(git.checkout_at));
    field(tr('当前数据版本','Applied data version'), version.applied);
    field(tr(local ? '本机采样时间' : '服务器快照时间', local ? 'Local sample time' : 'Server snapshot time'),
      date(version.sampled_at));
    const phases = {
      ready:['已就绪','Ready'], pending:['等待升级','Upgrade pending'], partial:['升级尚未完成','Upgrade incomplete'],
      running:['正在执行补丁','Applying patch'], unconfirmed:['等待补丁核对','Awaiting reconciliation'],
      failed:['补丁执行失败','Patch failed'], interrupted:['补丁执行中断','Patch interrupted'],
      uninitialized:['等待登记补丁基线','Patch baseline uninitialized'],
      unavailable:['补丁账本不可用','Patch ledger unavailable'], not_reported:['暂无补丁账本记录','Patch ledger not reported'],
    };
    const state = Object.hasOwn(phases, version.status) ? phases[version.status] : ['未知','Unknown'];
    field(tr('补丁状态','Patch status'), tr(...state));
    if (version.last_applied_patch) {
      field(tr('最近完成补丁','Last completed patch'), version.last_applied_patch + ' · ' + date(version.last_patch_at));
    }
    if (version.attempt != null && ['running','failed','interrupted','unconfirmed'].includes(version.status)) {
      field(tr('当前尝试','Current attempt'), String(version.attempt));
    }
    card.append(header, fields);
    if (version.error) {
      const details = element('details');
      details.open = expanded.has(host);
      details.addEventListener('toggle', () => {
        if (details.open) expanded.add(host);
        else expanded.delete(host);
      });
      details.append(element('summary',tr('查看补丁详情','View patch details')),element('pre',version.error));
      card.append(details);
    }
    const count = Number.isInteger(version.remaining) ? version.remaining : null;
    card.append(element('h4', tr('待应用补丁','Pending patches') + (count === null ? '' : ' · ' + count)));
    const pendingPatches = version.pending_patches ?? (version.patch ? [{id:version.patch,script:version.script}] : []);
    if (pendingPatches.length) {
      const list = element('ul');
      for (const patch of pendingPatches) list.append(element('li', [patch.id,patch.script].filter(Boolean).join(' · ')));
      card.append(list);
    } else {
      card.append(element('p', count === 0 ? tr('暂无待应用补丁。','No pending patches.')
        : tr('待应用补丁清单暂不可用。','The pending patch list is unavailable.')));
    }
    if (version.upstream) {
      const upstream = version.upstream;
      const heading = element('h4', tr('远端版本 · origin/master','Upstream version · origin/master'));
      const fields = element('dl');
      const field = (label, value) => fields.append(element('dt', label), element('dd', value ?? '—'));
      field(tr('远端版本','Upstream version'), upstream.full_version ?? upstream.version);
      field(tr('远端提交','Upstream commit'), upstream.revision?.slice(0,12));
      if (upstream.revision) fields.lastChild.title = upstream.revision;
      field(tr('远端采样时间','Upstream sample time'), date(upstream.sampled_at));
      if (upstream.status === 'stale' || (Number.isFinite(upstream.sampled_at) &&
          Date.now() / 1000 - upstream.sampled_at > 180)) {
        field(tr('远端检查状态','Upstream check status'), tr('显示上次成功采样','Showing the last successful sample'));
      }
      if (upstream.status === 'unavailable') {
        field(tr('远端检查状态','Upstream check status'), tr('远端版本暂不可用','Upstream version unavailable'));
      }
      if (upstream.applied) field(tr('计算清单时已应用版本','Applied version at preview'), upstream.applied);
      card.append(heading, fields);
      const patches = upstream.pending_patches;
      card.append(element('h4', tr('升级到远端待应用补丁','Patches required to reach upstream') +
        (patches ? ' · ' + patches.length : '')));
      if (patches?.length) {
        const list = element('ul');
        for (const patch of patches) list.append(element('li', patch.id + ' · ' + patch.script));
        card.append(list);
      } else {
        card.append(element('p', patches ? tr('没有待应用补丁。','No pending patches.')
          : tr('远端补丁清单暂不可用。','The upstream patch list is unavailable.')));
      }
    }
    if (!local && !git.revision) {
      card.append(element('p',tr('这份服务器快照未包含 Git 信息。','This server snapshot does not include Git metadata.')));
    }
    if (count > pendingPatches.length) {
      card.append(element('p',tr('快照只包含部分补丁明细。','This snapshot includes only part of the patch list.')));
    }
    return card;
  }
  async function inspect(host, previous) {
    pendingHosts.add(host);
    renderOverview();
    try {
      const result = await api('remote-inspect', previous ? {host, request_id:previous} : {host});
      inspections.set(host, {id:result.request_id ?? previous, state:result.status, receipt:result.receipt});
    } catch (failure) {
      inspections.set(host, {id:previous, error:failure.message});
    } finally {
      pendingHosts.delete(host);
      renderOverview();
    }
  }
  function renderOverview() {
    overviewHeading.textContent = tr('服务器概览','Server overview');
    const servers = data?.filter(row => !row.local || localServer) ?? [];
    if (!servers.length) {
      remoteResearch?.target(null);
      overview.replaceChildren(element('p', data
        ? tr('等待同步服务器快照。','Waiting for a synced server snapshot.')
        : tr('正在读取概览…','Loading overview…')));
      return;
    }
    const row = servers.find(server => server.host === selectedHost) || servers[0];
    selectedHost = row.host;
    const paired = !row.local && remoteInspectHost === row.host;
    remoteResearch?.target(paired ? row.host : null);
    const label = element('label', tr('服务器','Server'));
    const select = element('select');
    for (const server of servers) {
      const option = element('option', server.host);
      option.value = server.host;
      option.selected = server.host === selectedHost;
      select.append(option);
    }
    select.onchange = () => { selectedHost = select.value; renderOverview(); loadCompute(true); };
    label.append(select);
    const area = element('section');
    const fields = element('dl');
    const field = (name, value) => fields.append(element('dt', name), element('dd', value ?? tr('未知','Unknown')));
    const description = (table, value) => tr(...(Object.hasOwn(table, value) ? table[value] : ['未知','Unknown']));
    const result = inspections.get(row.host)?.receipt;
    const candidate = result?.state === 'succeeded' ? result.result : null;
    const captured = row.summary?.status;
    const newer = candidate?.source_host === row.host && Number.isFinite(candidate.sampled_at)
      && candidate.sampled_at > (captured?.sampled_at ?? 0)
      && candidate.sampled_at <= Date.now() / 1000 + 10;
    const status = newer ? candidate : captured;
    const queue = status?.queue, gpu = status?.resources;
    const age = newer ? Date.now() / 1000 - candidate.sampled_at : 0;
    const freshness = newer ? (age > 180 ? 'stale' : age > 60 ? 'waiting' : 'current') : row.summary?.freshness;
    field(tr('快照状态','Snapshot status'), freshness ? description({
      current:['近期快照','Recent snapshot'], waiting:['等待新快照','Waiting for a new snapshot'],
      stale:['快照过期','Snapshot expired'],
    }, freshness) : tr('等待新发布器的状态快照','Waiting for a host summary from the publisher'));
    field(tr('快照时间','Snapshot time'), date(status?.sampled_at));
    const checkout = status?.git.checkout ?? row.version.git?.revision;
    const upstream = status?.git.upstream ?? row.version.upstream?.revision;
    field(tr('检出与上游','Checkout and upstream'), checkout && upstream ?
      [checkout.slice(0,12), upstream.slice(0,12), checkout === upstream ? tr('一致','In sync') :
        tr('提交不同','Different commits')].join(' · ') : null);
    field(tr('上游采样','Upstream observed'), date(status?.git.upstream_sampled_at ?? row.version.upstream?.sampled_at));
    field(tr('运行中进程的代码','Running processes revision'), status?.git.running_revision?.slice(0,12));
    field(tr('训练队列','Training queue'), queue?.queued == null ? null :
      tr('排队 ','Queued ') + queue.queued + ' · ' + tr('运行 ','Running ') + queue.running);
    field(tr('准入原因','Admission status'), description({
      busy:['已有任务或锁占用','Active task or occupied lock'],
      gpu_memory:['显存占用','GPU memory busy'],
      data_rollback:['数据回滚保护','Data rollback protection'], backoff:['等待重试','Retry backoff'],
      mode_transition:['调度模式切换中','Scheduler mode transition'],
      no_eligible_schedules:['当前无可执行计划','No eligible schedule'],
      maintenance:['维护等待','Waiting for maintenance'], paused:['已暂停','Paused'],
    }, queue?.reason));
    if (queue?.checked_at != null) field(tr('最近准入检查','Last admission check'), date(queue.checked_at));
    if (gpu?.gpus.length) {
      const metrics = gpu.gpus.map(card => 'GPU ' + card.index + ' · ' +
        (card.utilization == null ? tr('利用率未知','Unknown utilization') : card.utilization + '%'));
      field(tr('显卡利用率','GPU utilization'), metrics.join(' / '));
      field(tr('资源采样','Resources observed'), date(gpu.sampled_at));
    } else {
      field(tr('显卡','GPU'), status ? tr('暂无可用采样','No GPU observation') : null);
    }
    if (status) {
      field(tr('安装核验','Installation check'), description({
        current:['一致','Matches'], drift:['有差异','Changes detected'], pending:['待安装','Pending'],
      }, status.installation.state));
      field(tr('安装核验时间','Installation checked'), date(status.installation.checked_at));
      field(tr('百度网盘','Baidu backup'), status.backup.error ? tr('最近一轮异常','Last tick reported an error') :
        description({idle:['批次空闲','Idle'], scan:['盘点中','Scanning'], pack:['打包中','Packing'],
          upload:['上传中','Uploading'], commit:['提交中','Committing'], catchup:['追补中','Catching up'], initial:['初始化','Starting'],
          awaiting_activation:['尚未启用','Awaiting activation'],
          awaiting_first_tick:['等待首次备份','Waiting for the first tick']}, status.backup.phase));
      if (status.backup.last_commit != null) field(tr('最近提交批次','Last backup commit'), status.backup.last_commit);
      if (status.backup.gaps != null) field(tr('备份缺口','Backup gaps'), status.backup.gaps);
      field(tr('备份检查','Backup checked'), date(status.backup.checked_at));
      if (status.backup.state_base_sequence != null) {
        field(tr('运行状态包','Runtime state package'),
          '#' + status.backup.state_base_sequence + ' · ' + date(status.backup.state_published_at));
      }
      if (status.backup.state_error) field(tr('状态包检查','State package check'),
        tr('本轮失败，等待重试','Last attempt failed. Retry pending.'));
      field(tr('最近恢复演练','Last restore drill'), date(status.backup.recovery_verified_at));
      if (status.rollback.state === 'protected' || status.rollback.state === 'needs_review') {
        field(tr('数据回滚','Data rollback'), status.rollback.state === 'protected'
          ? tr('准入保护中','Admission protected') : tr('保护记录待核实','Protection record needs review'));
        if (status.rollback.trusted != null) {
          field(tr('可信日／冻结截止','Trusted date / frozen cutoff'), status.rollback.trusted + ' / ' + status.rollback.cutoff);
        }
      }
    }
    const actions = element('div');
    if (!row.local && remoteInspectHost === row.host && status?.capabilities?.includes('remote_inspect')) {
      const prior = inspections.get(row.host);
      const checkPending = prior?.id && !prior.receipt && prior.state !== 'denied';
      const button = element('button', checkPending ? tr('查询原回执','Check receipt') : tr('核查服务器','Inspect server'));
      button.type = 'button';
      button.disabled = pendingHosts.has(row.host);
      button.onclick = () => inspect(row.host, checkPending ? prior.id : null);
      actions.append(button);
      if (prior) {
        const phrase = prior.error ?? (prior.receipt ? description({
          succeeded:['核查完成','Inspected'], unavailable:['服务器暂无近期摘要','Server has no recent snapshot'],
          rejected:['核查被拒绝','Inspection rejected'],
        }, prior.receipt.state) : description({pending:['等待服务器回执','Awaiting receipt'],
          uncertain:['送达待核实','Delivery uncertain'], denied:['服务器拒绝请求','Server rejected the request']},
          prior.state ?? 'pending'));
        field(tr('主动核查','Active inspection'), [phrase, prior.id].filter(Boolean).join(' · '));
        if (prior.receipt?.result?.sampled_at != null) {
          field(tr('核查数据时间','Inspected data time'), date(prior.receipt.result.sampled_at));
        }
      }
    }
    for (const [title, action] of [
      [tr('版本与补丁','Versions and patches'), () => showDetails('archive-versions')],
      [tr('任务中心','Task Center'), () => showTasks(row.host)],
      [tr('计算机状态','Computer status'), () => showDetails('archive-computer-status')],
      [tr('GPU 算力','GPU Compute'), () => showDetails('archive-compute')],
    ]) {
      const button = element('button', title);
      button.type = 'button';
      button.onclick = action;
      actions.append(button);
    }
    if (paired && remoteResearch) {
      const research = element('button', tr('远程科研','Remote research'));
      research.type = 'button';
      research.onclick = () => showDetails('archive-remote-research');
      actions.append(research);
    }
    area.append(label, fields, actions);
    overview.replaceChildren(area);
  }
  function render() {
    renderOverview();
    const content = [];
    if (error || !data) {
      const notice = element('p',error || tr('正在读取版本信息…','Loading version information…'));
      notice.setAttribute('role','status');
      content.push(notice);
    }
    if (data) {
      const list = element('div');
      list.className = 'archive-project-hosts';
      list.append(...data.map(hostCard));
      if (!localServer && !data.some(host => !host.local)) {
        const empty = element('section');
        empty.append(element('h3',tr('服务器','Server')),
          element('p',tr('等待 Syncthing 同步服务器的版本快照。','Waiting for the server version snapshot from Syncthing.')));
        list.append(empty);
      }
      content.push(list);
    }
    root.replaceChildren(...content);
  }
  async function load(force = true) {
    if (pending || (!force && performance.now() - sampled < 15000)) return;
    sampled = performance.now();
    pending = true;
    if (!data) render();
    try {
      const result = await api('project-status');
      data = result.hosts;
      localServer = result.local_server === true;
      remoteInspectHost = result.remote_inspect_host;
      error = '';
    } catch (failure) {
      error = tr('读取版本信息失败。','Could not load version information.') + ' ' + failure.message;
    } finally {
      pending = false;
      render();
      loadCompute();
    }
  }
  return {load, display(value) { lang = value; render(); renderCompute(); }};
}
