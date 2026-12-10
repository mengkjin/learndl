/* Project Console shell and managed instance list. */
import {mountTaskDashboard} from '/archive-task-dashboard.js';
const tokenMeta = document.querySelector('meta[name="archive-token"]');
const token = () => tokenMeta.content;
const kinds = ['tensorboard', 'optuna'];
const $ = id => document.getElementById(id);
const catalog = JSON.parse($('archive-catalog').textContent);
const modelGroups = Object.fromEntries(Object.entries(catalog.views).map(([view, service]) => [service.id, view]));
const groupNames = {
  ...Object.fromEntries(Object.values(catalog.views).map(service => [service.id, service.title])),
  tensorboard:['TensorBoard','TensorBoard'], optuna:['Optuna','Optuna'],
  research:['研究工作台','Research Workbench'],
};
const guest = document.documentElement.dataset.monitorRole === 'guest';
const groups = Object.keys(groupNames).filter(key => !guest || !['model_management','research'].includes(key));
const panels = {};
let lang = monitorNavigation.language();
let busy = false, refreshing = false, status, research;
let resourceSnapshot, resourceError = '', resourcePending = false, lastResourcePoll = -Infinity;
const archive = createProjectArchive({api, language:() => lang, token, mailOrigin:document.querySelector('meta[name="archive-mail-origin"]').content,
  catalog, mountTaskDashboard, onSettings:initializeSettings, onResearch:updateResearch, openResearch, onManagement:refreshResources});
const t = (zh, en) => lang === 'zh' ? zh : en;
const words = {limit:['实例上限','Instance limit'],
  save:['保存','Save'], openAll:['全部打开','Open all'], stopAll:['全部关闭','Stop all']};
const channel = typeof BroadcastChannel === 'function' ? new BroadcastChannel('learndl-experiments') : null;
async function api(path, body, retry = true) {
  const response = await fetch('/api/' + path, {method:body ? 'POST' : 'GET',
    headers:{Authorization:'Bearer ' + token(), 'Content-Type':'application/json'},
    body:body ? JSON.stringify(body) : undefined, cache:'no-store'});
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    if (retry && response.status === 403 && data?.error === 'Refresh the page to reconnect') {
      const page = await fetch(location.pathname, {cache:'no-store'});
      const fresh = new DOMParser().parseFromString(await page.text(),'text/html')
        .querySelector('meta[name="archive-token"]')?.content;
      if (fresh && fresh !== token()) {
        tokenMeta.content = fresh;
        window.monitorWarnings?.refresh?.();
        return api(path,body,false);
      }
    }
    throw Error(data?.error || 'HTTP ' + response.status);
  }
  return response.json();
}
function node(tag, text) {
  const element = document.createElement(tag);
  element.textContent = text;
  return element;
}
function bytes(value) {
  if (!Number.isFinite(value)) return '—';
  const exponent = Math.min(4, Math.max(0, Math.floor(Math.log2(value || 1) / 10)));
  return new Intl.NumberFormat(lang, {maximumFractionDigits:1}).format(value / 1024 ** exponent)
    + ' ' + ['B','KiB','MiB','GiB','TiB'][exponent];
}
function percent(value) {
  return Number.isFinite(value) ? new Intl.NumberFormat(lang, {maximumFractionDigits:1}).format(value) + '%' : '—';
}
function resourceServiceName(row) {
  if (row.service === 'experiments') return t('项目控制台网页服务','Project Console web service');
  const instance = status?.instances.find(item => item.pid === row.pid && item.created === row.created);
  const name = groupNames[row.service] ? t(...groupNames[row.service]) : row.service;
  return instance ? name + ' · ' + experimentName(instance) : name;
}
function renderResources() {
  $('archive-resource-heading').textContent = t('计算机状态','Computer status');
  const body = $('archive-resource-data'), note = $('archive-resource-status');
  note.textContent = resourceError || (resourceSnapshot ? '' : t('正在采集资源…','Sampling resources…'));
  note.hidden = !note.textContent;
  if (!resourceSnapshot) return;
  const {host, services} = resourceSnapshot;
  const usage = value => Array.isArray(value) ? bytes(value[0]) + ' / ' + bytes(value[1]) + ' · ' + percent(value[2]) : '—';
  const summary = node('dl');
  summary.className = 'archive-resource-summary';
  const metrics = [
    [t('本机内存','Host memory'),usage(host.memory)], [t('本机 CPU','Host CPU'),percent(host.cpu_percent)],
    [t('项目磁盘','Project disk'),usage(host.disk)],
    ...host.gpus.map(gpu => [gpu.name, percent(gpu.utilization) + ' · ' +
      bytes(gpu.used_mib == null ? null : gpu.used_mib * 1024 ** 2) + ' / ' +
      bytes(gpu.total_mib == null ? null : gpu.total_mib * 1024 ** 2)]),
  ];
  if (Number.isFinite(performance.memory?.usedJSHeapSize)) {
    metrics.push([t('浏览器 JS 堆（估算）','Browser JS heap (estimate)'),bytes(performance.memory.usedJSHeapSize)]);
  }
  for (const [label, value] of metrics) {
    const item = node('div');
    item.append(node('dt',label),node('dd',value));
    summary.append(item);
  }
  $('archive-resource-time').textContent = new Date(host.sampled_at * 1000).toLocaleTimeString(lang);
  const table = node('table');
  table.className = 'archive-resource-table';
  const headings = table.createTHead().insertRow();
  for (const label of [t('项目控制台与服务','Project Console and services'), 'CPU', t('内存 RSS','Memory RSS')]) {
    const heading = node('th',label);
    heading.scope = 'col';
    headings.append(heading);
  }
  const rows = table.createTBody();
  for (const service of services) {
    const row = rows.insertRow(), name = node('th',resourceServiceName(service));
    name.scope = 'row';
    const measured = service.measured_processes, count = service.process_count;
    name.append(node('small','PID ' + service.pid + ' · ' +
      (measured === count ? count : measured + '/' + count) + ' ' + t('个进程',count === 1 ? 'process' : 'processes')));
    row.append(name,node('td',percent(service.cpu_percent)),node('td',bytes(service.rss_bytes)));
  }
  const total = table.createTFoot().insertRow();
  const sum = key => {
    const values = services.map(row => row[key]).filter(Number.isFinite);
    return values.length ? values.reduce((left, right) => left + right, 0) : null;
  };
  const totalHeading = node('th',t('服务合计','Service total'));
  totalHeading.scope = 'row';
  total.append(totalHeading,node('td',percent(sum('cpu_percent'))),node('td',bytes(sum('rss_bytes'))));
  const hints = node('small',t('服务 CPU 的 100% 代表一个逻辑核。RSS 合计可能包含共享内存页。',
    '100% service CPU is one logical core. Total RSS can include shared memory pages.'));
  hints.className = 'archive-resource-notes';
  body.replaceChildren(summary,table,hints);
  if (host.errors.length) {
    const errors = node('details');
    errors.append(node('summary',t('采集说明','Sampling notes')),
      ...host.errors.map(error => node('div',error)));
    if (body.dataset.notesOpen === '1') errors.open = true;
    errors.ontoggle = () => { body.dataset.notesOpen = errors.open ? '1' : '0'; };
    body.append(errors);
  }
}
async function refreshResources(force = false) {
  if ($('archive-project-management').hidden || !$('archive-computer-status').open || document.hidden || resourcePending
      || (!force && performance.now() - lastResourcePoll < 5000)) return;
  resourcePending = true;
  lastResourcePoll = performance.now();
  try {
    resourceSnapshot = await api('resources');
    resourceError = '';
  } catch (error) {
    resourceError = t('计算机状态采集失败','Could not sample computer status') + ' · ' + error.message;
  } finally {
    resourcePending = false;
    renderResources();
  }
}
function setupGroup(key) {
  const grouped = kinds.includes(key);
  const panel = grouped ? $('panel').content.firstElementChild.cloneNode(true) : node('div');
  panel.id = key + '-instances';
  const list = grouped ? panel.querySelector('.instances') : panel;
  panels[key] = {panel, list};
  $('instance-groups').append(panel);
  if (grouped) {
    panel.querySelector('[data-key=openAll]').onclick = () => openRows(groupRows(key));
    panel.querySelector('[data-key=stopAll]').onclick = () => stopRows(groupRows(key));
  } else {
    panel.className = 'instance-service';
  }
}
function hasInstance(row) {
  return row && (row.pid || ['starting','restarting','stopping'].includes(row.state));
}
function groupRows(key) {
  if (key === 'research') return hasInstance(research) ? [research] : [];
  if (!status) return [];
  return modelGroups[key] ? status.model_services.filter(row => row.id === key && hasInstance(row))
    : status.instances.filter(row => row.kind === key);
}
const allRows = () => groups.flatMap(groupRows);
const modelView = row => modelGroups[row.id];
const isResearch = row => row.id === 'research';
const rowName = row => groupNames[row.id] ? t(...groupNames[row.id]) : experimentName(row);
const labelsByState = {
  running:['运行中','Running'], starting:['启动中','Starting'], restarting:['重启中','Restarting'],
  scanning:['扫描中','Scanning'], stopping:['关闭中','Stopping'], stopped:['已停止','Stopped'], unavailable:['未就绪','Not ready'],
  'not ready':['未就绪','Not ready'],
};
const rowState = row => row.state || row.status;
const running = row => ['running','scanning'].includes(rowState(row)) && Boolean(row.url);
const controllable = row => row.pid && row.controllable !== false
  && !['starting','restarting','stopping'].includes(rowState(row));

function openRow(row, select) {
  if (isResearch(row)) return openResearch();
  if (modelView(row)) archive.openModel(modelView(row), {select});
  else archive.openInstance(row, {select});
}
function openRows(rows) {
  for (const row of rows.filter(row => !isResearch(row) && running(row))) openRow(row, false);
}
function updateResearch(row) {
  if (guest) return;
  research = row;
  renderStatus();
}
async function getResearch() {
  const {services} = await api('control/services');
  const row = services.find(item => isResearch(item));
  if (!row) throw Error(t('研究工作台不可用。','Research Workbench is unavailable.'));
  updateResearch(row);
  return row;
}
async function waitForResearch(ready, cancelled = () => false) {
  const deadline = Date.now() + 75000;
  while (!cancelled() && Date.now() < deadline) {
    const row = await getResearch();
    if (row.error) throw Error(row.error);
    if (ready(row)) return row;
    await new Promise(resolve => setTimeout(resolve, 650));
  }
  if (!cancelled()) throw Error(t('等待研究工作台超时。','Timed out waiting for Research Workbench.'));
}
async function openResearch() {
  if (guest) return;
  const popup = window.open('about:blank','_blank');
  if (!popup) {
    const alert = $('error');
    alert.textContent = t('请允许打开新窗口。','Allow a new window to open.');
    window.alert(alert.textContent);
    return;
  }
  popup.opener = null;
  popup.document.body.textContent = t('正在连接研究工作台…','Connecting to Research Workbench…');
  try {
    const row = await getResearch();
    if (row.state === 'stopped') await api('control/action', {service:'research', action:'start'});
    const ready = running(row) ? row : await waitForResearch(running, () => popup.closed);
    if (ready && !popup.closed) popup.location.replace(ready.url);
  } catch (error) {
    if (!popup.closed) popup.document.body.textContent = error.message;
  }
}
async function operateResearch(row, action) {
  await api('control/action', {service:'research', action, pid:row.pid, created:row.created});
  await waitForResearch(current => action === 'stop' ? current.state === 'stopped'
    : running(current) && (current.pid !== row.pid || current.created !== row.created));
}
function closed(rows) {
  if (!rows.length) return;
  archive.closeStopped(rows);
  channel?.postMessage({stopped:rows});
}
async function runAction(work) {
  if (busy) return;
  busy = true;
  renderStatus();
  $('error').textContent = '';
  try {
    await work();
    channel?.postMessage('changed');
  } catch (error) {
    $('error').textContent = error.message;
  } finally {
    busy = false;
    renderStatus();
    await refresh();
  }
}
async function stopRows(rows) {
  const targets = rows.filter(controllable);
  const title = t('确认关闭以下实例？','Stop the following instances?');
  const names = targets.map(row => rowName(row) + ' · PID ' + row.pid);
  if (!targets.length || !confirm([title, ...names].join('\n'))) return;
  await runAction(async () => {
    const failures = [];
    const stop = async (name, action) => {
      try { await action(); }
      catch (error) { failures.push(name + ' · ' + error.message); }
    };
    for (const row of targets.filter(modelView)) {
      await stop(rowName(row), async () => {
        await archive.operateModel(modelView(row), 'stop', {wait:true, target:row});
        closed([{id:row.id, pid:row.pid, created:row.created}]);
      });
    }
    for (const row of targets.filter(isResearch)) await stop(rowName(row), () => operateResearch(row, 'stop'));
    for (const kind of kinds) {
      const selected = targets.filter(row => row.kind === kind).map(({pid, created}) => ({kind, pid, created}));
      if (!selected.length) continue;
      await stop(kind, async () => {
        try {
          await api('action', {action:'stop_all', kind, targets:selected});
          closed(selected);
        } catch (error) {
          // A batch can stop some dashboards before another target fails.
          const current = await api('status').catch(() => null);
          if (current) closed(selected.filter(target => !current.instances.some(row =>
            row.kind === kind && row.pid === target.pid && row.created === target.created)));
          throw error;
        }
      });
    }
    if (failures.length) throw Error(failures.join('\n'));
  });
}
async function restartRow(row) {
  if (isResearch(row)) return operateResearch(row, 'restart');
  if (modelView(row)) return archive.operateModel(modelView(row), 'restart', {wait:true, target:row});
  archive.restartMessage(row);
  try {
    const result = await api('action', {action:'restart', kind:row.kind, pid:row.pid, created:row.created});
    archive.reconnect(row, result.instance);
  } catch (error) {
    archive.restartMessage(row, error.message);
    throw error;
  }
}
function instanceRow(row, expanded) {
  const name = rowName(row), state = t(...(labelsByState[rowState(row)] || ['正在检查','Checking']));
  const item = document.createElement('div'), details = document.createElement('details');
  const summary = document.createElement('summary'), facts = document.createElement('dl');
  const actions = document.createElement('div');
  item.className = 'instance'; actions.className = 'instance-actions';
  details.dataset.instance = row.id || row.pid + ':' + row.created;
  details.open = expanded.has(details.dataset.instance);
  const heading = node('strong', name);
  heading.title = name;
  const pid = row.pid ? 'PID ' + row.pid : '—';
  summary.append(heading, node('small', state), node('small', pid));
  const date = row.created ? new Date(row.created * 1000).toLocaleString(lang === 'zh' ? 'zh-CN' : 'en-US') : '';
  const source = row.source === 'managed' || row.source === 'external' ? row.source : row.origin;
  const owner = source === 'managed' ? t('档案启动','Managed') : source === 'external' ? t('外部发现','External') : '';
  const fields = [
    [t('状态','Status'), state], ['PID', row.pid], [t('启动时间','Started'), date],
    [t('来源','Origin'), owner], [t('路径','Path'), row.archive_source || row.display_source || (!modelView(row) && !isResearch(row) && row.source)],
    [t('地址','Address'), row.url && (modelView(row) ? new URL('/' + modelView(row), location.href).href : monitorNavigation.address(row.url))], [t('错误','Error'), row.error],
  ];
  for (const [label, value] of fields) {
    if (value) facts.append(node('dt', label), node('dd', value));
  }
  const control = (label, handler, enabled = true) => {
    const button = node('button', label);
    button.type = 'button';
    button.disabled = busy || !enabled;
    button.onclick = handler;
    return button;
  };
  details.append(summary, facts);
  if (!modelView(row) && !isResearch(row) && row.source) {
    const email = control(t('发送邮件','Send email'), () => runAction(async () => {
      const result = await api('action', {action:'email', kind:row.kind, pid:row.pid, created:row.created});
      $('error').textContent = result.mail_status === 'sent' ? t('邮件已发送。','Email sent.')
        : t('邮件已交由项目队列重试。','The mail queue will retry delivery.');
    }));
    details.append(email);
  }
  actions.append(
    control(t('打开','Open'), () => openRow(row, true), running(row)),
    control(t('重启','Restart'), () => runAction(() => restartRow(row)), controllable(row) && Boolean(modelView(row) || isResearch(row) || row.source)),
    control(t('关闭','Stop'), () => stopRows([row]), controllable(row)),
  );
  item.append(details, actions);
  return item;
}
function renderStatus() {
  for (const kind of kinds) {
    const limit = status?.limits[kind], input = $(kind + '-limit');
    if (!input) continue;
    input.disabled = $(kind + '-save').disabled = busy || limit === undefined;
    if (limit !== undefined && !input.dataset.edited) input.value = limit;
  }
  const rowsByGroup = groups.map(key => [key, groupRows(key)]);
  const activeRows = rowsByGroup.flatMap(([, rows]) => rows);
  $('archive-open-instances').hidden = !activeRows.length;
  $('open-all').disabled = busy || !activeRows.some(row => !isResearch(row) && running(row));
  $('stop-all').disabled = busy || !activeRows.some(controllable);
  for (const [key, rows] of rowsByGroup) {
    const {panel, list} = panels[key];
    panel.hidden = !rows.length;
    if (kinds.includes(key)) {
      panel.querySelector('[data-key=openAll]').disabled = busy || !rows.some(running);
      panel.querySelector('[data-key=stopAll]').disabled = busy || !rows.some(controllable);
      const limit = status?.limits[key];
      panel.querySelector('h4').textContent = t(...groupNames[key]) + (limit === undefined ? '' : ' · ' + rows.length + ' / ' + limit);
    }
    const signature = JSON.stringify([lang, busy, rows.map(({uptime, ...row}) => row)]);
    if (list.dataset.signature === signature) continue;
    const expanded = new Set([...list.querySelectorAll('details[open]')].map(details => details.dataset.instance));
    list.replaceChildren(...rows.map(row => instanceRow(row, expanded)));
    list.dataset.signature = signature;
  }
}
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  try { status = await api('status'); renderStatus(); archive.update(status); await refreshResources(); }
  catch (e) { $('error').textContent = e.message; }
  finally { refreshing = false; }
}
function labels() {
  monitorNavigation.apply(lang);
  document.title = $('title').textContent = t('项目控制台','Project Console');
  archive.labels();
  renderResources();
  $('archive-open-instances-heading').textContent = t('运行中的实例','Running instances');
  for (const el of document.querySelectorAll('[data-key]')) el.textContent = t(...words[el.dataset.key]);
  renderStatus();
}
for (const key of groups) setupGroup(key);
function initializeSettings() {
  for (const kind of kinds) {
    $(kind + '-limit').oninput = event => { event.target.dataset.edited = 'true'; };
    $(kind + '-save').onclick = () => runAction(async () => {
      const result = await api('action', {action:'limit', kind, value:Number($(kind + '-limit').value)});
      status.limits = result.limits;
      delete $(kind + '-limit').dataset.edited;
    });
  }
  $('lang').value = lang;
  $('lang').onchange = e => {
    lang = e.target.value; localStorage.setItem('learndl-language', lang); labels();
  };
  labels();
}
$('archive-computer-status').ontoggle = () => refreshResources();
$('open-all').onclick = () => openRows(allRows());
$('stop-all').onclick = () => stopRows(allRows());
$('refresh-page').onclick = async event => {
  const button = event.currentTarget;
  button.disabled = true;
  $('error').textContent = '';
  try { await Promise.all([archive.refreshModel(), refresh(), refreshResources(true)]); } finally { button.disabled = false; }
};
if (channel) channel.onmessage = ({data}) => {
  if (Array.isArray(data?.stopped)) archive.closeStopped(data.stopped);
  refresh();
};
window.addEventListener('focus', refresh);
document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
labels(); archive.init(); refresh(); setInterval(refresh, 2000);
