import renderTerminal from './live_output.js';

export function mountTaskDashboard(root, {
  settings = root, token, mode, query = location.search, native = false,
  language = monitorNavigation.language(), reportWarnings, setComputerQuery,
}) {
const $ = id => root.getElementById(id) || settings.getElementById(id);
let active = !native;
let pollTimer;
const interval = mode === 'finished' ? 15000 : 5000;
const finished = mode === 'finished';
const styleKey = 'learndl-tasks-output-style';
const sizeKey = 'learndl-tasks-terminal-size';
const viewKey = 'learndl-tasks-list-view';
const keywordsKey = 'learndl-tasks-category-keywords';
const categorySortKey = 'learndl-tasks-category-sort';
const customOrderKey = 'learndl-tasks-custom-category-order';
const categoryCollator = new Intl.Collator('en', {sensitivity: 'base'});
const modelUpdateKeyword = 'non_production_model_update';
const rlExperimentKeyword = 'rl_experiment';
const rlKeywordMigration = 'learndl-tasks-category-rl-added';
const defaultKeywords = [
  modelUpdateKeyword, rlExperimentKeyword, 'schedule_model', 'daily_update', 'weekly_update',
  'nightly_maintenance', 'production_model_update', 'continuous_maintenance',
  'announcement_update', 'storage_insights',
];
const maxKeywords = 32;
const words = {
  title: ['任务中心', 'Task Center'], settings: ['设置', 'Settings'],
  listView: ['任务列表视图', 'Task list view'], flatList: ['单一列表', 'Single list'],
  categoryList: ['按类别', 'By category'], categoryKeywords: ['分类关键词', 'Category keywords'],
  categorySort: ['类别排序', 'Category order'],
  recentCategories: finished ? ['最新完成', 'Latest finished'] : ['最新开始', 'Latest started'],
  defaultOrder: ['默认顺序（按英文）', 'Default (alphabetical)'], customOrder: ['自定义顺序', 'Custom order'],
  editCategoryOrder: ['调整类别顺序', 'Arrange categories'],
  keyword: ['关键词', 'Keyword'], addKeyword: ['添加', 'Add'], removeKeyword: ['移除', 'Remove'],
  moveUp: ['上移', 'Move up'], moveDown: ['下移', 'Move down'], other: ['其他', 'Other'],
  outputStyle: ['输出样式', 'Output Style'], colored: ['彩色文本', 'Colored text'],
  terminalSize: ['终端字号', 'Terminal font size'],
  plain: ['纯文本', 'Text only'],
  running: ['运行中', 'Running'], finished: ['已完成', 'Finished'],
  filters: ['筛选', 'Filters'], taskList: ['任务列表', 'Task list'],
  computer: ['计算机', 'Computer'], allComputers: ['全部计算机', 'All computers'],
  allRemote: ['全部远程', 'All remote computers'], local: ['本机', 'Local'],
  computerUnavailable: ['所选计算机暂不可用', 'Selected computer unavailable'],
  complete: ['完成', 'Complete'], failed: ['错误', 'Error'], killed: ['已终止', 'Killed'],
  skipped: ['已跳过', 'Skipped'], paused: ['已暂停', 'Paused'],
  patchOutput: ['版本补丁运行输出', 'Version patch output'],
  waitingOutput: ['等待补丁输出', 'Waiting for patch output'],
  attemptNumber: ['执行次数', 'Attempt'],
  runParts: ['调度与脚本日志', 'Scheduler and script logs'], scheduler: ['调度', 'Scheduler'],
  exitCode: ['退出码', 'Exit code'], schedulerRecord: ['调度执行记录', 'Scheduler execution record'],
  queued_at: ['进入队列', 'Queued'], registered_at: ['登记调度', 'Run registered'],
  started_at: ['启动', 'Started'], exited_at: ['子进程退出', 'Child exited'],
  term_at: ['请求终止', 'Termination requested'], kill_at: ['强制终止', 'Kill requested'],
  finished_at: ['调度结束', 'Run finalized'],
  starting: ['启动中', 'Starting'], queued: ['排队中', 'Queued'], stale: ['状态过期', 'Stale'],
  exited: ['进程已退出', 'Process exited'],
  startTime: ['开始时间', 'Started'], ended: ['结束时间', 'Ended'],
  scriptName: ['脚本名', 'Script name'], startDate: ['开始日期', 'Start date'],
  endDate: ['结束日期', 'End date'], dateFrom: ['从', 'From'], dateTo: ['到', 'Through'],
  invalidRange: ['日期范围的起始日期应早于或等于截止日期', 'The first date must be on or before the last date'],
  history: ['全部', 'History'], lastDay: ['最近一天', 'Last day'],
  lastWeek: ['最近一周', 'Last week'], lastMonth: ['最近一月', 'Last month'],
  previous: ['上一页', 'Previous'], next: ['下一页', 'Next'],
  followTask: ['跟随最新任务', 'Follow latest task'],
  kill: ['终止任务', 'Terminate task'], confirmText: ['确认终止此任务', 'I confirm termination of this task'],
  cancel: ['取消', 'Cancel'], details: ['任务详情', 'Task details'],
  source: ['输出文件', 'Output file'], generation: ['日志代次', 'Log generation'],
  earlier: ['加载更早输出', 'Load earlier output'],
  reload: ['重新加载日志', 'Reload logs'], outputPage: ['输出页', 'Output page'],
  bottom: ['回到底部', 'Jump to bottom'], report: ['完整 HTML 报告', 'Full HTML report'],
  download: ['下载报告', 'Download report'], status: ['状态', 'Status'],
  script: ['脚本', 'Script'], duration: ['耗时', 'Duration'], origin: ['来源', 'Source'],
  background: ['后台', 'Background'], taskId: ['任务 ID', 'Task ID'],
  phase: ['调度阶段', 'Managed phase'], children: ['子进程', 'Child PIDs'],
  sampled: ['上次采样', 'Last sample'], lastOutput: ['最近输出', 'Last output'],
  availableUntil: ['保留至', 'Available until'], empty: ['暂无运行任务', 'No running tasks'],
  noFinished: ['没有符合条件的任务', 'No matching tasks'],
  selectFinished: ['从列表选择任务查看详情和输出', 'Select a task from the list to view its details and output'],
  noHosts: ['等待 Syncthing 同步服务器快照', 'Waiting for server snapshots in Syncthing'],
  firstSample: ['等待首次采样', 'Waiting for first sample'],
  waitingSample: ['等待新快照', 'Waiting for a new snapshot'],
  delayedSample: ['任务列表更新延迟', 'Task list update delayed'],
  patchingSample: ['正在应用补丁，任务列表暂未刷新', 'Applying a patch. The task list has not refreshed yet.'],
  resumingSample: ['补丁已结束，等待任务列表恢复', 'Patch finished. Waiting for the task list to refresh.'],
  lastTaskSample: ['任务列表上次采样', 'Last task list sample'],
  syncing: ['部分输出正在同步', 'Some output is still syncing'],
  collecting: ['服务器正在收集日志', 'Server is collecting output'],
  missing: ['源日志有缺失', 'Some source output is missing'],
  noOutput: ['暂无输出', 'No output yet'],
  unavailable: ['输出文件或缓存不可用', 'Output source or cache unavailable'],
  records: ['条记录', 'records'], results: ['条任务', 'tasks'],
  nightly_maintenance: ['夜间维护', 'Nightly maintenance'],
  continuous_maintenance: ['持续维护', 'Continuous maintenance'],
  daily_update: ['日更', 'Daily update'], weekly_update: ['周更', 'Weekly update'],
  production_model_update: ['生产模型更新', 'Production model update'],
  announcement_update: ['公告下载', 'Announcement update'],
  storage_insights: ['存储盘点', 'Storage insights'],
  idle_worklist: ['模型训练', 'Model training'],
  businessSchedule: ['Watchdog 业务调度', 'Watchdog business schedule'],
  lastCompleted: ['上次完成', 'Last completed'], nextTrigger: ['下次计划触发', 'Next scheduled trigger'],
  nextStart: ['下次启动', 'Next start'], lastAttempt: ['最近一次结束', 'Last attempt ended'],
  whenReady: ['条件满足后启动', 'Starts when eligible'], noFixedStart: ['暂无固定时间', 'No fixed time'],
  checkEvery: ['检查间隔（秒）', 'Check interval (seconds)'],
  pausedUntil: ['业务暂停至', 'Business tasks paused until'],
  latestModel: ['最近完成模型', 'Last completed model'], latestSchedule: ['最近完成排期', 'Last completed schedule'],
  trainingQueue: ['运行及已入队', 'Active and queued'], futureTraining: ['工作清单待排期', 'Pending worklist schedules'],
  noTrainingQueued: ['暂无运行中或已入队的模型', 'No active or queued models'],
  noTrainingPlanned: ['工作清单暂无待排期模型', 'No pending worklist schedules'],
  trainingPlannedUnavailable: ['暂无法读取训练工作清单', 'Training worklist unavailable'],
  retryFrom: ['最早重试', 'Earliest retry'],
  scheduledPassed: ['计划时间已到，等待新采样', 'Scheduled time reached, awaiting a new sample'],
  idle: ['空闲', 'Idle'], waiting: ['等待中', 'Waiting'],
  pending: ['待处理', 'Pending'], stopped: ['已停用', 'Stopped'],
  maintenanceNotices: ['近期通知与日志', 'Recent notices and logs'],
  maintenanceWork: ['断点进度', 'Checkpoint progress'],
  replayWorkers: ['计算进程', 'Compute workers'],
  replayCoverage: ['计时命中', 'Timing coverage'],
  replayPeakMemory: ['进程峰值合计', 'Sum of worker memory peaks'],
  replayRemaining: ['预计剩余', 'Estimated remaining'],
  replayActivity: ['计算进程动态', 'Worker activity'],
  replayEvents: ['近期计算告警', 'Recent worker warnings and errors'],
  replay_starting: ['启动中', 'Starting'],
  replay_preparing: ['准备输入', 'Preparing inputs'],
  replay_calculating: ['计算中', 'Calculating'],
  replay_parked: ['等待协调进程', 'Waiting for coordinator'],
  replay_failed: ['计算失败', 'Worker failed'],
  checkpointCount: ['本轮断点数', 'Checkpoints this run'],
  lastConfirmed: ['最近确认项', 'Last verified item'],
  'Financial PIT': ['财务 PIT 预检', 'Financial PIT'],
  partitions: ['分区', 'partitions'],
  factor_values: ['因子值', 'Factor values'],
  risk_tables: ['风险表', 'Risk tables'],
  prepare_shards: ['准备分片', 'Preparing shards'],
  merge_shards: ['合并分片', 'Merging shards'],
  factor_dates: ['因子日期', 'factor dates'],
  stat_dates: ['统计日期', 'statistics dates'],
  table_dates: ['表日期', 'table dates'],
  shards: ['分片', 'shards'],
  error: ['错误', 'Error'], checkpoint: ['断点', 'Checkpoint'],
  lifecycle: ['生命周期检查', 'Lifecycle check'],
  cacheHealth: ['输出缓存维护', 'Output cache maintenance'],
  timeoutProtection: ['超时保护', 'Timeout protection'],
  watchdogHealthy: ['Watchdog 正常', 'Watchdog healthy'],
  disabled: ['已停用', 'Disabled'],
  heartbeatMissing: ['心跳过期或缺失', 'Heartbeat missing or stale'],
  terminateGroup: ['整个进程组将被终止，自动恢复也将停用。', 'The entire process group will stop and automatic recovery will be disabled.'],
  terminateProcess: ['将终止选中的脚本进程。', 'The selected script process will stop.'],
};
let lang = language;
let style = (localStorage.getItem(styleKey) ?? localStorage.getItem('learndl-tasks-finished-style'))
  === 'text' ? 'text' : 'colored';
let categorized = localStorage.getItem(viewKey) === 'category';
let keywords = readKeywords();
let categorySort = readCategorySort();
let openCategory = null;
let selectedGroup = null;
const categoryPages = new Map();
let hosts = [];
let computer = new URLSearchParams(query).get('computer') || 'all';
let host = '';
let remote = false;
let cursorStack = [null];
let nextCursor = null;
let selectedFinished = null;
let partOwner = null;
let selectedPart = null;
let identity = '';
let task = null;
let source = 0;
let generation = null;
let outputPage = null;
let loadedReport = '';
let currentBlock = null;
let older = [];
let earlierSyncing = false;
let confirmation = null;
let revision = 0;
let manualRequests = 0;
let listSignature = '';
let categorySignature = '';
let scriptFilterTimer;
const pinned = new Map();

const t = key => words[key]?.[lang === 'en' ? 1 : 0] || key;
const labelStatus = status => t(status === 'error' ? 'failed' : status);
const taskStatus = row => {
  if (row.status === 'stale') return t('exited');
  return labelStatus(row.phase === 'queued' ? 'queued' : row.status);
};
const taskKey = row => JSON.stringify([row.host_id, row.task_id]);
const computerLabel = row => row.host_id === 'local' ? row.computer + ' (' + t('local') + ')' : row.computer;
const nameOf = path => path.split(/[\\/]/).at(-1);
const displayName = row => row.display_name || nameOf(row.script);
const date = value => value ? new Date(value * 1000).toLocaleString(lang === 'zh' ? 'zh-CN' : 'en-US') : '—';
const terminal = $('terminal');
const viewport = terminal.querySelector('.live-output');
const jump = terminal.querySelector('button');
const sizeInput = $('terminal-size');

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function readKeywords() {
  try {
    const words = JSON.parse(localStorage.getItem(keywordsKey));
    if (Array.isArray(words) && words.length <= maxKeywords &&
        words.every(word => typeof word === 'string' && word.trim() && word.trim().length <= 64)) {
      const distinct = new Map(words.map(word => [word.trim().toLowerCase(), word.trim()]));
      if (!distinct.has(modelUpdateKeyword) && distinct.size < maxKeywords) distinct.set(modelUpdateKeyword, modelUpdateKeyword);
      if (!localStorage.getItem(rlKeywordMigration)) {
        if (!distinct.has(rlExperimentKeyword) && distinct.size < maxKeywords) {
          distinct.set(rlExperimentKeyword, rlExperimentKeyword);
          localStorage.setItem(keywordsKey, JSON.stringify([...distinct.values()]));
        }
        localStorage.setItem(rlKeywordMigration, '1');
      }
      return [...distinct.values()];
    }
  } catch {}
  return [...defaultKeywords];
}

function categoryLabel(index) {
  return keywords[index] ?? t('other');
}

function readCategorySort() {
  const sort = localStorage.getItem(categorySortKey);
  return ['latest', 'custom'].includes(sort) ? sort : 'default';
}

function categoryOrder() {
  const indices = keywords.map((_, index) => index);
  indices.sort((left, right) => categoryCollator.compare(keywords[left], keywords[right]));
  const other = keywords.length;
  const defaults = [...indices, other];
  if (categorySort !== 'custom') return defaults;
  let saved;
  try { saved = JSON.parse(localStorage.getItem(customOrderKey)); } catch {}
  if (!Array.isArray(saved)) return defaults;
  const indexFor = new Map(keywords.map((word, index) => [word.toLowerCase(), index]));
  indexFor.set(null, other);
  const order = [...new Set(saved.map(key => indexFor.get(key)).filter(index => index !== undefined))];
  const missing = indices.filter(index => !order.includes(index));
  if (order.at(-1) === other) order.splice(order.length - 1, 0, ...missing);
  else order.push(...missing);
  if (!order.includes(other)) order.push(other);
  return order;
}

function renderCategorySettings() {
  $('category-sort-setting').hidden = !categorized;
  $('category-sort').value = categorySort;
  $('custom-category-settings').hidden = !categorized || categorySort !== 'custom';
  if ($('custom-category-settings').hidden) return;
  const list = $('custom-category-order');
  const order = categoryOrder();
  list.replaceChildren(...order.map((index, position) => {
    const label = categoryLabel(index);
    const item = element('li');
    item.append(element('span', label));
    for (const [offset, glyph, name] of [[-1, '↑', 'moveUp'], [1, '↓', 'moveDown']]) {
      const button = element('button', glyph);
      const destination = position + offset;
      button.type = 'button';
      button.disabled = destination < 0 || destination >= order.length;
      button.title = t(name) + ' ' + label;
      button.setAttribute('aria-label', button.title);
      button.onclick = event => {
        event.stopPropagation();
        [order[position], order[destination]] = [order[destination], order[position]];
        localStorage.setItem(customOrderKey, JSON.stringify(order.map(key => keywords[key]?.toLowerCase() ?? null)));
        renderCategorySettings();
        const row = list.children[destination];
        const buttons = row.querySelectorAll('button');
        const next = buttons[offset < 0 ? 0 : 1];
        (next.disabled ? buttons[offset < 0 ? 1 : 0] : next).focus();
        updateNow();
      };
      item.append(button);
    }
    return item;
  }));
}

function visiblePages() {
  if (!categorized || openCategory === null || openCategory === -1) return cursorStack;
  if (!categoryPages.has(openCategory)) categoryPages.set(openCategory, [null]);
  return categoryPages.get(openCategory);
}

function renderKeywords() {
  $('category-keywords').replaceChildren(...keywords.map((keyword, index) => {
    const item = element('li');
    item.append(element('span', keyword));
    for (const [glyph, label, offset] of [['↑', 'moveUp', -1], ['↓', 'moveDown', 1], ['×', 'removeKeyword', 0]]) {
      const button = element('button', glyph);
      button.type = 'button';
      button.title = t(label) + ' ' + keyword;
      button.setAttribute('aria-label', button.title);
      const destination = index + offset;
      button.disabled = destination < 0 || destination >= keywords.length;
      button.onclick = event => {
        // Rebuilding the list detaches this button before the toolbar's outside-click listener.
        event.stopPropagation();
        keywords.splice(index, 1);
        if (offset) keywords.splice(destination, 0, keyword);
        saveKeywords();
      };
      item.append(button);
    }
    return item;
  }));
  $('add-keyword').hidden = keywords.length >= maxKeywords;
}

function saveKeywords() {
  localStorage.setItem(rlKeywordMigration, '1');
  localStorage.setItem(keywordsKey, JSON.stringify(keywords));
  renderKeywords();
  renderCategorySettings();
  applyFilters();
}

async function request(path, options = {}) {
  const headers = {Authorization: 'Bearer ' + (typeof token === 'function' ? token() : token)};
  const method = options.body ? 'POST' : 'GET';
  if (options.body) headers['Content-Type'] = 'application/json';
  const url = (native ? path.replace(/^\/api\//, '/api/tasks/') : path) + (options.query ? '?' + new URLSearchParams(options.query) : '');
  const response = await fetch(url, {method, headers, body: options.body && JSON.stringify(options.body)});
  if (options.blob && response.ok) return response.blob();
  const result = await response.json();
  if (!response.ok) throw Error(result.error || response.statusText);
  return result;
}

function message(text = '') {
  $('error').textContent = text;
  $('error').hidden = !text;
}

function labels() {
  if (!native) monitorNavigation.apply(lang);
  updateSidebarLabel();
  $('task-list-width').setAttribute('aria-label', lang === 'en' ? 'Resize task list width' : '调整任务列表宽度');
  $('task-list-height').setAttribute('aria-label', lang === 'en' ? 'Resize task list height' : '调整任务列表高度');
  root.querySelector('nav').setAttribute('aria-label', t('title'));
  $('cards').setAttribute('aria-label', t('taskList'));
  viewport.setAttribute('aria-label', lang === 'en' ? 'Task output' : '任务输出');
  $('preview').title = t('report');
  if (!native) document.title = t('title');
  const labelNodes = [...root.querySelectorAll('[data-label]')];
  if (settings !== root) labelNodes.push(...settings.querySelectorAll('[data-label]'));
  labelNodes.forEach(node => {node.textContent = t(node.dataset.label);});
  $('new-keyword').setAttribute('aria-label', t('keyword'));
  renderKeywords();
  renderCategorySettings();
  if (!native) $('language').value = lang;
  $('style').value = style;
}

function applyTerminalSize() {
  const state = viewport.liveOutputState;
  // Preserve the visible log line when the new font changes wrapping.
  const line = state && !state.following &&
    Array.from(viewport.firstElementChild.children).find(row => row.offsetTop + row.offsetHeight > viewport.scrollTop);
  const offset = line ? (viewport.scrollTop - line.offsetTop) / Math.max(1, line.offsetHeight) : 0;
  const size = sizeInput.value;
  viewport.style.setProperty('--terminal-size', size + 'px');
  const label = size + ' px';
  $('terminal-size-value').textContent = label;
  sizeInput.setAttribute('aria-valuetext', label);
  if (state) {
    if (state.following) viewport.scrollTop = viewport.scrollHeight;
    else if (line) viewport.scrollTop = line.offsetTop + offset * line.offsetHeight;
    state.top = viewport.scrollTop;
  }
}

function duration(row) {
  if (!row.start_time || (row.status === 'stale' && !row.end_time) || (finished && !row.end_time)) return '—';
  const seconds = Math.max(0, Math.floor((row.end_time || Date.now() / 1000) - row.start_time));
  return [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
    .map(n => String(n).padStart(2, '0')).join(':');
}

let taskWarnings = [];
function showRemoteWarnings() {
  if (native) reportWarnings?.(taskWarnings);
  else window.monitorWarnings?.setSpecific(taskWarnings);
}
if (!native) window.addEventListener('monitor-warnings-ready', showRemoteWarnings);

function renderComputers(localComputer) {
  const choices = [['all', t('allComputers')], ['local', computerLabel({host_id: 'local', computer: localComputer})],
    ['remote', t('allRemote')], ...hosts.map(server => [server.id, server.name])];
  if (!choices.some(([id]) => id === computer)) choices.push([computer, t('computerUnavailable')]);
  setOptions($('computer'), choices, computer);
  const messages = hosts.filter(server => ['all', 'remote', server.id].includes(computer))
    .flatMap(server => {
      const status = server.sample_status;
      if (!status) return [];
      const details = [server.name, t(status)];
      if (['patchingSample', 'resumingSample'].includes(status) && server.sampled_at) {
        details.push(t('lastTaskSample') + ' ' + date(server.sampled_at));
      }
      return [details.join(' · ')];
    });
  if (computer === 'remote' && !hosts.length) messages.push(t('noHosts'));
  $('sample').textContent = messages.join('   |   ');
  $('sample').hidden = !messages.length;
  showRemoteWarnings();
}

function setOptions(select, values, value) {
  const signature = JSON.stringify(values);
  if (select.dataset.signature !== signature) {
    select.replaceChildren(...values.map(([key, title]) => {
      const option = element('option', title);
      option.value = key;
      return option;
    }));
    select.dataset.signature = signature;
  }
  select.value = value;
}

function renderHealth(health) {
  const footer = $('health');
  if (!health) {
    footer.hidden = true;
    return;
  }
  const labels = {task_lifecycle: 'lifecycle', task_monitor_cache: 'cacheHealth', task_timeouts: 'timeoutProtection'};
  let warned = false;
  const items = Object.entries(health).map(([name, item]) => {
    const status = item.payload.disabled ? t('disabled') : item.stale ? t('heartbeatMissing') : date(item.last_run);
    warned ||= item.stale;
    return t(labels[name]) + ' · ' + status;
  });
  footer.textContent = (warned ? '' : t('watchdogHealthy') + ' · ') + items.join('   |   ');
  footer.classList.toggle('warning', warned);
  footer.hidden = false;
}

function categoryCardsMinimum() {
  const cards = $('cards');
  const first = cards.firstElementChild;
  if (!cards.closest('.task-category') || !first?.matches('.card')) return 0;
  const last = cards.children[Math.min(3, cards.childElementCount) - 1];
  return Math.ceil(last.getBoundingClientRect().bottom - first.getBoundingClientRect().top);
}

function updateCardsMinimum() {
  $('cards').style.setProperty('--task-cards-min-height', categoryCardsMinimum() + 'px');
}

const categoryCardResize = new ResizeObserver(updateCardsMinimum);

function renderCards(packet, active, pinKey) {
  const rows = packet.tasks;
  const categories = categorized ? packet.categories : null;
  const order = categories ? packet.category_order ?? categoryOrder() : null;
  const title = finished ? 'finished' : 'running';
  const queued = !categories && !finished ? rows.filter(row => row.phase === 'queued').length : 0;
  const count = categories ? packet.total : rows.length - queued;
  $('queue-title').textContent = t(title) + ' (' + count + ')'
    + (queued ? ' · ' + t('queued') + ' (' + queued + ')' : '');
  $('follow-task').disabled = !pinned.has(pinKey);
  const signature = JSON.stringify([lang, pinKey, active, rows, categories, order, categories && keywords]);
  if (signature === listSignature) return;
  listSignature = signature;
  const list = $('category-list');
  const pane = $('task-cards');
  const cards = $('cards');
  const scroll = cards.scrollTop;
  const focusedCategory = root.activeElement?.dataset.category;
  const buttons = rows.map(row => {
    const button = element('button', undefined, 'card');
    button.title = row.script;
    button.dataset.taskId = row.task_id;
    button.dataset.hostId = row.host_id;
    const key = taskKey(row);
    button.setAttribute('aria-pressed', String(key === active));
    const secondary = [taskStatus(row), date(finished ? row.end_time : row.start_time)];
    if (finished) secondary.push(duration(row));
    const summary = element('span', undefined, 'muted');
    if (row.computer === 'mengkjin-server') {
      summary.append(element('span', row.computer, 'card-computer-highlight'));
      if (row.host_id === 'local') summary.append(' (' + t('local') + ')');
    } else {
      summary.append(computerLabel(row));
    }
    summary.append(' · ' + secondary.join(' · '));
    button.append(element('strong', displayName(row)), summary);
    button.onclick = () => {
      if (finished) selectedFinished = key;
      else pinned.set(pinKey, key);
      updateNow();
    };
    return button;
  });
  cards.replaceChildren(...buttons);
  pane.hidden = Boolean(categories && !categories[openCategory]);
  $('task-list-height').hidden = Boolean(categories && !rows.length);
  const layout = categories ? JSON.stringify([lang, keywords, categories, order, openCategory]) : '';
  if (categories && order) {
    if (!pane.hidden && !rows.length) cards.append(element('div', t('noFinished'), 'category-empty muted'));
    if (layout !== categorySignature) {
      list.replaceChildren(...order.flatMap(index => {
        const count = categories[index];
        if (!count) return [];
        const category = element('section', undefined, 'task-category');
        const toggle = element('button', undefined, 'category-toggle');
        const expanded = index === openCategory;
        toggle.dataset.category = index;
        toggle.setAttribute('aria-expanded', String(expanded));
        const body = element('div');
        body.id = 'task-category-' + index;
        body.hidden = !expanded;
        toggle.setAttribute('aria-controls', body.id);
        toggle.append(element('span', (expanded ? '▾ ' : '▸ ') + categoryLabel(index)), element('span', String(count), 'muted'));
        toggle.onclick = () => {
          openCategory = expanded ? -1 : index;
          changeFinishedPage();
        };
        if (expanded) body.append(pane);
        category.append(toggle, body);
        return [category];
      }));
      if (pane.hidden) list.append(pane);
      if (focusedCategory !== undefined) list.querySelector(`[data-category="${focusedCategory}"]`)?.focus({preventScroll: true});
    }
  } else {
    if (pane.parentElement !== list || categorySignature) list.replaceChildren(pane);
  }
  categorySignature = layout;
  categoryCardResize.disconnect();
  updateCardsMinimum();
  if (categories) buttons.slice(0, 3).forEach(button => categoryCardResize.observe(button));
  cards.scrollTop = scroll;
}

function renderFinishedSummary(packet) {
  const {counts, total, next_cursor} = packet;
  const pages = visiblePages();
  nextCursor = next_cursor;
  $('finished-pagination').hidden = categorized && !(packet.categories?.[openCategory] > 0);
  $('prev-page').disabled = pages.length < 2;
  $('next-page').disabled = !nextCursor;
  const count = categorized ? packet.categories?.[openCategory] ?? 0 : total;
  $('page-info').textContent = `${pages.length} · ${count} ${t('results')}`;
  $('counts').textContent = Object.entries(counts).map(([name, count]) => labelStatus(name) + ' ' + count).join(' · ');
}

function listQuery() {
  const query = {
    view: 'combined',
    computer,
    script: $('script-filter').value.trim(),
  };
  if (categorized) {
    query.keywords = JSON.stringify(keywords);
    query.category_order = JSON.stringify(categoryOrder());
    if (categorySort === 'latest') query.category_recent = '1';
    if (openCategory !== null) query.category = openCategory;
  }
  if (!finished) return query;
  query.statuses = [...root.querySelectorAll('[name=status]:checked')].map(node => node.value).join(',');
  query.window = $('window').value;
  for (const range of root.querySelectorAll('[data-date-range]')) {
    const from = range.querySelector('[data-bound=from]').value;
    const through = range.querySelector('[data-bound=before]').value;
    if (from && through && from > through) throw Error(t('invalidRange'));
    if (from) query[range.dataset.dateRange + '_from'] = new Date(from + 'T00:00:00').getTime() / 1000;
    if (through) {
      const day = new Date(through + 'T00:00:00');
      day.setDate(day.getDate() + 1);
      day.setHours(0, 0, 0, 0);
      query[range.dataset.dateRange + '_before'] = day.getTime() / 1000;
    }
  }
  const cursor = visiblePages().at(-1);
  if (cursor) [query.cursor_time, query.cursor_id, query.cursor_host] = cursor;
  return query;
}

function resetOutput() {
  currentBlock = null;
  older = [];
  earlierSyncing = false;
  outputPage = null;
  $('output-info').textContent = '';
  $('earlier').hidden = true;
  $('report').open = false;
  $('preview').hidden = true;
  $('preview').removeAttribute('srcdoc');
  loadedReport = '';
  viewport.liveOutputState = undefined;
  viewport.firstElementChild.replaceChildren();
  jump.hidden = true;
}

function selectTask(nextIdentity) {
  if (identity === nextIdentity) return;
  identity = nextIdentity;
  task = null;
  source = 0;
  generation = null;
  $('details').open = false;
  $('task').hidden = true;
  resetOutput();
}

function choosePart(row) {
  const owner = row ? taskKey(row) : null;
  const panel = $('run-parts');
  if (owner !== partOwner) {
    partOwner = owner;
    selectedPart = null;
    panel.open = false;
  }
  const parts = row?.parts || [];
  panel.hidden = parts.length < 2;
  if (panel.hidden) return row?.task_id;
  if (!parts.some(part => part.task_id === selectedPart)) {
    selectedPart = (parts.slice(1).find(part => part.status === row.status) || parts[1]).task_id;
  }
  const signature = JSON.stringify([lang, parts, selectedPart]);
  if ($('part-buttons').dataset.signature !== signature) {
    $('part-buttons').dataset.signature = signature;
    $('part-buttons').replaceChildren(...parts.map((part, index) => {
      const button = element('button', [t(index ? 'script' : 'scheduler'), nameOf(part.script),
                                       taskStatus(part)].join(' · '));
      button.setAttribute('aria-pressed', String(selectedPart === part.task_id));
      button.onclick = () => { selectedPart = part.task_id; updateNow(); };
      return button;
    }));
  }
  return selectedPart;
}

function displayTask(row, group) {
  $('empty').hidden = true;
  $('task').hidden = false;
  $('script').textContent = displayName(group);
  $('task-status').textContent = [computerLabel(group), taskStatus(group), date(group.start_time), duration(group)].join(' · ');
  const metadata = {
    computer: computerLabel(group), status: taskStatus(row), script: row.script, taskId: row.task_id, startTime: date(row.start_time),
    ended: row.end_time ? date(row.end_time) : null, PID: row.pid, origin: row.source,
    background: finished && row.background ? '✓' : null,
    phase: row.phase, exitCode: row.exit_code, children: row.child_pids?.length ? row.child_pids.join(', ') : null,
    availableUntil: row.expires_at ? date(row.expires_at) : null,
  };
  $('metadata').replaceChildren(...Object.entries(metadata).filter(([,value]) => value != null)
    .flatMap(([key,value]) => [element('dt', t(key)), element('dd', value)]));
  const server = hosts.find(entry => entry.id === host);
  const sampling = remote && !row.archived && (server?.sample_status ?? 'firstSample');
  const sample = $('remote-sample');
  sample.hidden = !remote;
  sample.textContent = remote ? [!row.archived && t('sampled') + ' ' + date(server?.sampled_at),
    t('lastOutput') + ' ' + date(row.output_at), sampling && t(sampling)].filter(Boolean).join(' · ') : '';
  $('command').textContent = row.cmd || '';
  $('command').hidden = !row.cmd;
  $('exit-error').textContent = [row.exit_message, row.exit_error].filter(Boolean).join('\n');
  $('exit-error').hidden = !$('exit-error').textContent;
  const stop = $('stop-task');
  stop.hidden = remote || finished || !row.active;
  stop.disabled = Boolean(row.kill_reason);
  stop.title = row.kill_reason || '';
  const files = row.files || [];
  source = Math.min(source, Math.max(0, files.length - 1));
  $('source').hidden = $('source-label').hidden = !files.length;
  setOptions($('source'), files.map((file, index) => [index, file.path]), source);
  const histories = (row.previous || []).map(history => history.generation);
  if (row.generation != null) histories.push(row.generation);
  if (!histories.includes(generation)) generation = null;
  $('generation').hidden = $('generation-label').hidden = !remote || histories.length < 2;
  setOptions($('generation'), histories.map(value => [value, String(value + 1)]), generation ?? row.generation);
  $('reload').hidden = !remote;
  $('report').hidden = remote || !finished || !files[source]?.html;
}

function outputQuery() {
  const query = {task: task.task_id, style, source};
  if (remote) {
    query.host = host;
    if (generation != null) query.generation = generation;
  }
  if (outputPage != null) query.page = outputPage;
  return query;
}

function showTerminal(content, options = {}) {
  renderTerminal({data: {content: content || '', style, ...options}, parentElement: terminal,
    onJump: remote ? () => {
      older = [];
      earlierSyncing = false;
      updateNow();
    } : undefined});
}

function drawRemote(block, {prepend = false} = {}) {
  if (block.content != null) currentBlock = block;
  const content = [...older, currentBlock].filter(Boolean).map(part => part.content).filter(Boolean);
  if (content.length || block.content != null) {
    showTerminal(content.join(style === 'text' ? '\n' : ''), {prepend});
  }
  $('earlier').hidden = !(older[0] || currentBlock)?.start;
  $('output-info').textContent = [
    block.syncing || earlierSyncing ? t('syncing') : '',
    task.gap ? t('missing') : '',
    !task.complete && !task.syncing && task.phase !== 'queued' ? t('collecting') : '',
    !content.length && !block.syncing ? t('noOutput') : '',
  ].filter(Boolean).join(' · ');
}

async function loadOutput(version) {
  if (task.task_id.startsWith('managed:scheduler:') && (remote ? !task.syncing && !task.offset : !task.files?.length)) {
    const events = task.scheduler_events?.length ? task.scheduler_events
      : [['started_at', task.start_time], ['finished_at', task.end_time]];
    const lines = [[t('taskId'), task.task_id], ...events.filter(([, stamp]) => stamp != null)
                   .map(([event, stamp]) => [date(stamp), t(event)]), [t('phase'), task.phase],
                   [t('exitCode'), task.exit_code], [t('failed'), task.exit_error]];
    // The scheduler ledger retains these events even when stdout went only to journald.
    const content = lines.filter(([, value]) => value != null).map(([key, value]) => key + '  ' + value).join('\n');
    viewport.firstElementChild.textContent = content;
    $('output-page').hidden = $('output-page-label').hidden = true;
    $('output-info').textContent = t('schedulerRecord');
    return;
  }
  if (remote) {
    if (task.syncing) {
      $('output-info').textContent = t('syncing');
      return;
    }
    const query = outputQuery();
    if (currentBlock && viewport.liveOutputState?.following === false && !currentBlock.syncing) {
      query.start = currentBlock.start;
      query.before = currentBlock.end;
    }
    const block = await request('/api/remote/output', {query});
    if (version !== revision) return;
    if (older.length && currentBlock && block.start !== currentBlock.start) older = [];
    drawRemote(block);
    return;
  }
  const result = task.files?.length ? await request('/api/output', {query: outputQuery()}) : {content: ''};
  if (version !== revision) return;
  showTerminal(result.content, {startAtTop: finished});
  $('output-info').textContent = result.unavailable ? t('unavailable') : result.total_pages
    ? `${result.record_count} ${t('records')} · ${result.page + 1}/${result.total_pages}`
    : result.content ? '' : t('noOutput');
  const page = $('output-page');
  page.hidden = $('output-page-label').hidden = !finished || !(result.total_pages > 1);
  if (!page.hidden && root.activeElement !== page) {
    page.max = result.total_pages;
    page.value = result.page + 1;
  }
}

const openBusinessDetails = new Set();
let businessRenderKey;
const businessDate = value => Number.isFinite(value) ? new Date(value * 1000).toLocaleString(lang === 'en' ? 'en' : 'zh-CN') : '—';
const businessOutcome = value => t(({success:'complete', failed:'error', timed_out:'error', cancelled:'killed'})[value] ?? value);

function businessDetails(host, name, item) {
  const details = element('details');
  details.dataset.businessKey = JSON.stringify([host, name, item]);
  details.open = openBusinessDetails.has(details.dataset.businessKey);
  return details;
}

function workProgressLabel(progress) {
  if (!progress || !Number.isInteger(progress.done) || !Number.isInteger(progress.total)) return '';
  return `${t(progress.step)} · ${progress.done.toLocaleString()}/${progress.total.toLocaleString()} ${t(progress.unit)}`;
}

function maintenanceDetail(host, name, run) {
  const content = element('div');
  const progress = run.work_progress;
  const work = workProgressLabel(progress);
  const detail = [run.task, run.stage, run.item,
    !work && Number.isInteger(run.completed) && Number.isInteger(run.total) ? `${run.completed}/${run.total}` : '',
    run.reason, run.checkpoint_at ? `${t('checkpoint')} ${businessDate(run.checkpoint_at)}` : ''].filter(Boolean);
  if (detail.length) content.append(element('p', detail.join(' · ')));
  if (work) {
    const label = `${t('maintenanceWork')} · ${work}`;
    content.append(element('p', label, 'maintenance-work-label'));
    if (progress.total > 0) {
      const meter = element('progress', undefined, 'maintenance-work-meter');
      meter.max = progress.total;
      meter.value = progress.done;
      meter.setAttribute('aria-label', label);
      content.append(meter);
    }
    if (progress.last_completed) {
      content.append(element('p', `${t('lastConfirmed')} · ${progress.last_completed}`, 'muted'));
    }
  }
  if (Number.isInteger(run.checkpoint_count)) {
    content.append(element('p', `${t('checkpointCount')} · ${run.checkpoint_count.toLocaleString()}`, 'muted'));
  }
  const replay = run.factor_replay;
  if (replay && Number.isInteger(replay.workers) && Number.isInteger(replay.limit)
      && Number.isFinite(replay.coverage) && Number.isFinite(replay.throughput)
      && Number.isFinite(replay.peak_bytes)) {
    const duration = seconds => Number.isFinite(seconds) ? `${(seconds / 60).toFixed(1)} min` : '—';
    const metrics = [
      `${t('replayWorkers')} ${replay.workers}/${replay.limit}`,
      `${t('replayCoverage')} ${(replay.coverage * 100).toFixed(0)}%`,
      `${replay.throughput.toFixed(1)} ${t('factor_dates')}/s`,
      `${t('replayPeakMemory')} ${(replay.peak_bytes / 2 ** 30).toFixed(1)} GiB`,
      `${t('replayRemaining')} ${duration(replay.remaining_seconds)}`,
    ];
    content.append(element('p', metrics.join(' · ')));
    const ranges = element('ul');
    for (const range of Array.isArray(replay.ranges) ? replay.ranges : []) {
      ranges.append(element('li', [`${range.first}–${range.last}`, range.date, duration(range.remaining_seconds)]
        .filter(Boolean).join(' · ')));
    }
    if (ranges.childElementCount) content.append(ranges);
  }
  const activity = run.factor_replay_activity;
  if (activity?.workers?.length) {
    content.append(element('strong', t('replayActivity')));
    const workers = element('ul');
    for (const worker of activity.workers) {
      workers.append(element('li', [`PID ${worker.pid}`, t(`replay_${worker.phase}`),
        [worker.factor, worker.date].filter(Boolean).join('/')].filter(Boolean).join(' · ')));
    }
    content.append(workers);
  }
  if (activity?.events?.length) {
    const events = businessDetails(host, name, 'factor-replay-events');
    events.append(element('summary', `${t('replayEvents')} · ${activity.events.length}`));
    const list = element('ul');
    for (const event of activity.events) {
      list.append(element('li', [event.level.toUpperCase(), `PID ${event.pid}`,
        [event.factor, event.date].filter(Boolean).join('/'), event.message].filter(Boolean).join(' · ')));
    }
    events.append(list);
    content.append(events);
  }
  if (run.notices?.length) {
    const notices = businessDetails(host, name, 'notices');
    notices.append(element('summary', t('maintenanceNotices')));
    for (const notice of run.notices) {
      const item = businessDetails(host, name, notice.id);
      const report = element('pre', [notice.detail, notice.log].filter(Boolean).join('\n\n'));
      report.style.whiteSpace = 'pre-wrap';
      item.append(element('summary', [notice.status, notice.delivery].join(' · ')), report);
      notices.append(item);
    }
    content.append(notices);
  }
  return content;
}

function trainingDetail(run) {
  const content = element('div');
  const last = run.last_training;
  if (last) {
    if (last.model) content.append(element('p', [t('latestModel'), last.model].join(' · ')));
    content.append(element('p', [t('latestSchedule'), last.schedule].join(' · ')));
  }
  const queue = (run.training ?? []).map(item => [
    item.model && item.model !== item.schedule ? `${item.model} (${item.schedule})` : item.schedule,
    t(item.phase === 'queued' ? 'waiting' : 'running'),
    item.retry_at ? `${t('retryFrom')} ${businessDate(item.retry_at)}` : '',
  ].filter(Boolean).join(' · '));
  for (const [label, entries, empty] of [
    ['trainingQueue', queue, 'noTrainingQueued'],
    ['futureTraining', run.planned, run.planned ? 'noTrainingPlanned' : 'trainingPlannedUnavailable'],
  ]) {
    content.append(element('strong', t(label)));
    if (entries?.length) {
      const list = element('ul');
      list.append(...entries.map(entry => element('li', entry)));
      content.append(list);
    } else {
      content.append(element('p', t(empty), 'muted'));
    }
  }
  return content;
}

function businessService(host, name, run, maintenance) {
  const title = element('span', undefined, 'business-row');
  const status = !run.enabled ? 'disabled' : maintenance?.status ?? run.status;
  let next = '—';
  if (run.enabled) {
    next = run.next_at ? businessDate(run.next_at)
      : t(name === 'continuous_maintenance' || name === 'idle_worklist' ? 'whenReady' : 'noFixedStart');
    if (run.next_at && run.next_at <= Date.now() / 1000) next += ` (${t('scheduledPassed')})`;
  }
  title.append(element('strong', [t(name), t(status)].join(' · ')),
    element('span', [t('lastCompleted'), businessDate(run.last_completed_at)].join(' · ')),
    element('span', [t(run.next_at ? 'nextTrigger' : 'nextStart'), next].join(' · ')));
  const work = workProgressLabel(maintenance?.work_progress);
  if (work) title.append(element('span', work, 'business-progress-summary'));
  const extra = element('div');
  if (run.last_ended_at && run.last_ended_at !== run.last_completed_at) {
    extra.append(element('p', [t('lastAttempt'), businessDate(run.last_ended_at), businessOutcome(run.last_outcome)].join(' · ')));
  }
  if (run.interval_seconds) extra.append(element('p', [t('checkEvery'), run.interval_seconds].join(' · ')));
  if (maintenance) extra.append(maintenanceDetail(host, name, maintenance));
  if (name === 'idle_worklist' && (run.enabled || run.last_training)) extra.append(trainingDetail(run));
  if (!extra.textContent) {
    const row = element('div', undefined, 'business-service');
    row.append(title);
    return row;
  }
  const row = businessDetails(host, name, 'service');
  row.className = 'business-service';
  const summary = element('summary');
  summary.append(title);
  row.append(summary, extra);
  return row;
}

function renderMaintenance(hosts = [], schedules = []) {
  const panel = $('data-maintenance');
  const container = $('business-status-rows');
  if (!container) return;
  const key = JSON.stringify([lang, hosts, schedules]);
  if (key === businessRenderKey) return;
  businessRenderKey = key;
  for (const details of container.querySelectorAll('details[data-business-key]')) {
    if (details.open) openBusinessDetails.add(details.dataset.businessKey);
    else openBusinessDetails.delete(details.dataset.businessKey);
  }
  const maintenance = new Map(hosts.map(host => [host.name, host.channels]));
  const sections = [];
  for (const host of schedules) {
    const section = element('section', undefined, 'business-host');
    const header = element('header');
    header.append(element('strong', host.name), element('span', [t('sampled'), businessDate(host.sampled_at)].join(' · '), 'muted'));
    if (host.paused_until > Date.now() / 1000) {
      header.append(element('span', [t('pausedUntil'), businessDate(host.paused_until)].join(' · ')));
    }
    const channels = maintenance.get(host.name);
    section.append(header);
    for (const [name, run] of Object.entries(host.services)) {
      section.append(businessService(host.name, name, run, channels?.[name]));
    }
    maintenance.delete(host.name);
    sections.push(section);
  }
  for (const [host, channels] of maintenance) {
    const section = element('section', undefined, 'business-host');
    for (const [name, run] of Object.entries(channels)) {
      const row = element('div', undefined, 'business-service');
      row.append(element('strong', [host, t(name), t(run.status)].join(' · ')), maintenanceDetail(host, name, run));
      section.append(row);
    }
    sections.push(section);
  }
  container.replaceChildren(...sections);
  panel.hidden = !sections.length;
}

function renderPatchOutput(patches) {
  const panel = $('patch-output');
  panel.hidden = !patches.length;
  const rows = $('patch-output-rows');
  const previous = new Map(Array.from(rows.children, section => [section.dataset.key, section]));
  for (const patch of patches) {
    const key = JSON.stringify([patch.name, patch.patch, patch.attempt]);
    let section = previous.get(key);
    if (!section) {
      section = element('section');
      section.dataset.key = key;
      section.append(element('strong'), element('div', '', 'muted'), element('pre'));
      rows.append(section);
    }
    previous.delete(key);
    const [heading, meta, log] = section.children;
    heading.textContent = [patch.name, patch.patch, patch.script].filter(Boolean).join(' · ');
    meta.textContent = [t('attemptNumber'), patch.attempt ?? '—', '·', t('sampled'), date(patch.sampled_at)].join(' ');
    const text = patch.output_tail?.trimEnd() || t('waitingOutput');
    if (log.textContent !== text) {
      const follow = log.scrollHeight - log.clientHeight - log.scrollTop < 4;
      log.textContent = text;
      if (follow) log.scrollTop = log.scrollHeight;
    }
  }
  for (const section of previous.values()) section.remove();
}

async function refresh() {
  const version = ++revision;
  try {
    const packet = await request('/api/' + mode, {query: listQuery()});
    if (version !== revision) return;
    const rows = packet.tasks;
    if (categorized && packet.active_category >= 0) openCategory = packet.active_category;
    hosts = packet.servers;
    taskWarnings = packet.warnings ?? [];
    renderComputers(packet.local_computer);
    if (finished) {
      renderFinishedSummary(packet);
    } else {
      renderMaintenance(packet.data_maintenance, packet.business_schedule);
      renderPatchOutput(packet.running_patches ?? []);
    }
    renderHealth(packet.health);
    const pinKey = categorized ? JSON.stringify([computer, openCategory]) : computer;
    if (!rows.some(row => taskKey(row) === pinned.get(pinKey))) pinned.delete(pinKey);
    if (finished && !rows.some(row => taskKey(row) === selectedFinished)) selectedFinished = null;
    const active = finished ? selectedFinished : pinned.get(pinKey) || (rows.length ? taskKey(rows[0]) : null);
    renderCards(packet, active, pinKey);
    const group = rows.find(row => taskKey(row) === active);
    selectedGroup = group;
    const part = choosePart(group);
    remote = Boolean(group && group.host_id !== 'local');
    host = remote ? group.host_id : '';
    selectTask(group ? JSON.stringify([active, part]) : '');
    if (!group) {
      $('task').hidden = true;
      $('empty').hidden = false;
      $('empty').textContent = t(packet.total ? 'selectFinished' : finished ? 'noFinished' : 'empty');
      return;
    }
    const row = await request(remote ? '/api/remote/task' : '/api/task', {query: {host, task: part}});
    if (version !== revision) return;
    if (remote && generation == null && task?.generation != null && row.generation !== task.generation) {
      resetOutput();
    }
    task = row;
    displayTask(row, group);
    await loadOutput(version);
  } catch (error) {
    if (version === revision) message(error.message);
  }
}

function updateNow() {
  if (!active) return;
  message();
  return refresh();
}

async function manual(action) {
  ++manualRequests;
  try { await action(); }
  catch (error) { message(error.message); }
  finally { --manualRequests; }
}

$('earlier').onclick = () => manual(async () => {
  if (!task || !currentBlock) return;
  const version = ++revision;
  const before = (older[0] || currentBlock).start;
  const button = $('earlier');
  button.disabled = true;
  try {
    const query = {...outputQuery(), before};
    const block = await request('/api/remote/output', {query});
    if (version !== revision) return;
    if (block.content != null) older.unshift(block);
    earlierSyncing = Boolean(block.syncing);
    drawRemote(currentBlock, {prepend: true});
  } finally {
    button.disabled = false;
  }
});

$('computer').onchange = event => {
  computer = event.target.value;
  if (native) setComputerQuery?.(computer);
  else {
    const url = new URL(location.href);
    if (computer === 'all') url.searchParams.delete('computer');
    else url.searchParams.set('computer', computer);
    history.replaceState(history.state, '', url);
  }
  applyFilters();
};
sizeInput.oninput = () => {
  applyTerminalSize();
  localStorage.setItem(sizeKey, sizeInput.value);
};
$('follow-task').onclick = () => {
  pinned.delete(categorized ? JSON.stringify([computer, openCategory]) : computer);
  updateNow();
};
$('list-view').onchange = event => {
  categorized = event.target.value === 'category';
  localStorage.setItem(viewKey, event.target.value);
  renderCategorySettings();
  cursorStack = [null];
  if (categorized && selectedGroup) {
    const names = [displayName(selectedGroup), nameOf(selectedGroup.script),
      ...(selectedGroup.parts || []).map(part => nameOf(part.script))].map(name => name.toLowerCase());
    const activity = selectedGroup.cmd === 'watchdog / idle_worklist / ' + modelUpdateKeyword ?
      keywords.findIndex(word => word.toLowerCase() === modelUpdateKeyword) : -1;
    const index = activity >= 0 ? activity : keywords.findIndex(word => names.some(name => name.includes(word.toLowerCase())));
    openCategory = index < 0 ? keywords.length : index;
    if (!finished) pinned.set(JSON.stringify([computer, openCategory]), taskKey(selectedGroup));
  } else {
    openCategory = null;
  }
  updateNow();
};
$('category-sort').onchange = event => {
  categorySort = event.target.value;
  localStorage.setItem(categorySortKey, categorySort);
  renderCategorySettings();
  updateNow();
};
$('add-keyword').onsubmit = event => {
  event.preventDefault();
  const input = $('new-keyword');
  const keyword = input.value.trim();
  if (!keyword || keywords.length >= maxKeywords || keywords.some(word => word.toLowerCase() === keyword.toLowerCase())) return;
  keywords.push(keyword);
  input.value = '';
  saveKeywords();
};
$('style').onchange = event => {
  style = event.target.value;
  localStorage.setItem(styleKey, style);
  if (!remote || !currentBlock) return updateNow();
  manual(async () => {
    const version = ++revision;
    const query = outputQuery();
    const blocks = await Promise.all([...older, currentBlock].map(block =>
      request('/api/remote/output', {query: {...query, start: block.start, before: block.end}})));
    if (version !== revision) return;
    if (blocks.every(block => block.content != null)) {
      currentBlock = blocks.pop();
      older = blocks;
      drawRemote(currentBlock);
    } else {
      resetOutput();
      updateNow();
    }
  });
};
if (!native) $('refresh-page').onclick = updateNow;
if (!native) $('language').onchange = event => {
  lang = event.target.value;
  localStorage.setItem('learndl-language', lang);
  labels();
  updateNow();
};
$('source').onchange = event => {source = Number(event.target.value); resetOutput(); updateNow();};
$('generation').onchange = event => {generation = Number(event.target.value); resetOutput(); updateNow();};
$('output-page').onchange = event => {
  if (event.target.checkValidity()) {
    outputPage = Number(event.target.value) - 1;
    updateNow();
  }
};
$('reload').onclick = () => manual(async () => {
  if (!task) return;
  const version = ++revision;
  await request('/api/remote/reload', {body: {host, task: task.task_id}});
  if (version !== revision) return;
  resetOutput();
  await updateNow();
});
function changeFinishedPage() {
  selectedFinished = null;
  $('cards').scrollTop = 0;
  updateNow();
}

function applyFilters() {
  clearTimeout(scriptFilterTimer);
  cursorStack = [null];
  categoryPages.clear();
  openCategory = null;
  changeFinishedPage();
}

$('filters').onchange = applyFilters;
$('window').onchange = applyFilters;
$('script-filter').oninput = () => {
  clearTimeout(scriptFilterTimer);
  scriptFilterTimer = setTimeout(applyFilters, 250);
};
$('prev-page').onclick = () => {
  const pages = visiblePages();
  if (pages.length > 1) {
    pages.pop();
    changeFinishedPage();
  }
};
$('next-page').onclick = () => {
  if (nextCursor) {
    visiblePages().push(nextCursor);
    changeFinishedPage();
  }
};

$('stop-task').onclick = () => manual(async () => {
  if (!task || remote || finished) return;
  const selected = identity;
  const prepared = await request('/api/kill/prepare', {body: {task: task.task_id}});
  if (identity !== selected) return;
  confirmation = prepared;
  $('confirmed').checked = false;
  $('execute').disabled = true;
  $('kill-info').textContent = [t(prepared.managed ? 'terminateGroup' : 'terminateProcess'),
    prepared.script, 'PID ' + prepared.pid, date(prepared.started)].join(' · ');
  $('confirm').showModal();
});
$('confirmed').onchange = event => {$('execute').disabled = !event.target.checked;};
$('execute').onclick = () => manual(async () => {
  if (!confirmation || !$('confirmed').checked) return;
  const prepared = confirmation;
  confirmation = null;
  $('execute').disabled = true;
  $('confirm').close();
  const result = await request('/api/kill/confirm', {body: {token: prepared.token}});
  await updateNow();
  message(result.message);
});
$('confirm').addEventListener('close', () => {confirmation = null;});

$('report').addEventListener('toggle', () => manual(async () => {
  if (!$('report').open || !task || remote) return;
  const key = JSON.stringify([identity, source]);
  if (key === loadedReport) return;
  $('report-info').textContent = '';
  try {
    const report = await request('/api/report', {query: outputQuery()});
    if (key !== JSON.stringify([identity, source])) return;
    $('preview').srcdoc = '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'">' + report.html;
    $('preview').hidden = false;
    loadedReport = key;
  } catch (error) {
    if (key === JSON.stringify([identity, source])) $('report-info').textContent = error.message;
  }
}));
$('download').onclick = () => manual(async () => {
  const filename = task.files[source].name;
  const blob = await request('/api/download', {query: outputQuery(), blob: true});
  const url = URL.createObjectURL(blob);
  const link = element('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

const workspace = $('workspace');
const updateSidebarLabel = bindSidebarToggle(workspace, $('sidebar-toggle'), 'learndl-tasks-list-collapsed',
  collapsed => lang === 'en' ? (collapsed ? 'Expand task list' : 'Collapse task list')
    : (collapsed ? '展开任务列表' : '收起任务列表'));
bindPanelResize($('task-list-width'), $('sidebar'), {axis:'x', owner:workspace, property:'--sidebar-width',
  key:'learndl-tasks-list-width', min:168, max:() => Math.max(168, Math.floor(workspace.clientWidth * .55))});
bindPanelResize($('task-list-height'), $('cards'), {axis:'y', property:'--sidebar-list-height',
  key:'learndl-tasks-list-height', min:() => Math.max(72, categoryCardsMinimum()), max:() => Math.floor(innerHeight * .78)});

labels();
$('list-view').value = categorized ? 'category' : 'flat';
const savedSize = Number(localStorage.getItem(sizeKey));
if (Number.isInteger(savedSize) && savedSize >= Number(sizeInput.min) && savedSize <= Number(sizeInput.max)) {
  sizeInput.value = savedSize;
}
applyTerminalSize();
root.querySelector(`nav a[href="${finished ? '/finished' : '/'}"]`)?.setAttribute('aria-current', 'page');
for (const id of ['finished-window', 'filters', 'counts']) $(id).hidden = !finished;
$('finished-pagination').hidden = !finished;
$('follow-task').hidden = finished;
let polling = false;
async function poll() {
  if (!active || polling) return;
  polling = true;
  try {
    if (!document.hidden && !manualRequests && !$('confirm').open) await refresh();
  } finally {
    polling = false;
    if (active) pollTimer = setTimeout(poll, interval);
  }
}
if (active) poll();
return {
  load: updateNow,
  display(value) {
    lang = value;
    if (!active) {
      categorized = localStorage.getItem(viewKey) === 'category';
      style = localStorage.getItem(styleKey) === 'text' ? 'text' : 'colored';
      keywords = readKeywords();
      categorySort = readCategorySort();
      $('list-view').value = categorized ? 'category' : 'flat';
      const size = localStorage.getItem(sizeKey);
      if (size) sizeInput.value = size;
      applyTerminalSize();
    }
    labels();
  },
  computer: () => computer,
  setComputer(value) {
    if (value === computer) return;
    computer = value;
    if (active) applyFilters();
  },
  setActive(value) {
    if (active === value) return;
    active = value;
    if (!active) clearTimeout(pollTimer);
    else {
      const nextView = localStorage.getItem(viewKey) === 'category';
      const nextStyle = localStorage.getItem(styleKey);
      if (nextView !== categorized) {
        categorized = nextView;
        openCategory = null;
        cursorStack = [null];
      }
      if (nextStyle) style = nextStyle === 'text' ? 'text' : 'colored';
      keywords = readKeywords();
      categorySort = readCategorySort();
      $('list-view').value = categorized ? 'category' : 'flat';
      const size = localStorage.getItem(sizeKey);
      if (size) sizeInput.value = size;
      applyTerminalSize();
      labels();
      showRemoteWarnings();
      poll();
    }
  },
};
}

const standalone = document.querySelector('meta[name="task-token"]');
if (standalone) mountTaskDashboard(document, {
  token: standalone.content,
  mode: location.pathname === '/finished' ? 'finished' : 'running',
});
