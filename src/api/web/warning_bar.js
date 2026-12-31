/* Warning presentation for the Project Console toolbar. */
const warningOperations = new Set(['version_patch', 'installation_preview', 'remote_install', 'restart_dependency',
  'restart_dependencies', 'rescan_storage', 'open_task_host', 'open_mail_issue']);

// Compatibility with warning feeds from service processes that have yet to reload.
const legacyWarningSolutions = new Map([
  ['upgrade', {id:'upgrade', label:['升级', 'Upgrade'], operation:'version_patch'}],
  ['retry', {id:'retry', label:['重试补丁', 'Retry patch'], operation:'version_patch'}],
  ['installation', {id:'installation', label:['查看安装差异', 'View installation changes'], operation:'installation_preview'}],
]);

function warningChanged(previous, next, id) {
  if (previous === next) return false;
  if (previous === undefined || next === undefined) return true;
  const classify = fingerprint => {
    if (typeof fingerprint?.content === 'string' && Array.isArray(fingerprint.failures)) return fingerprint;
    const [level, title, source, fields, solutions] = JSON.parse(fingerprint);
    let stable = fields?.filter(field => field.transient == null);
    let actions = solutions;
    const affected = [];
    if (id === 'reload-services') {
      // Recovered services disappear from both the detail rows and the restart button.
      for (const field of stable ?? []) affected.push(JSON.stringify(field));
      stable = [];
      actions = solutions?.map(action => {
        if (action.operation !== 'restart_dependencies' || !Array.isArray(action.target?.targets)) return action;
        for (const target of action.target.targets) affected.push(JSON.stringify(target));
        return {...action, target:{...action.target, targets:[]}};
      }) ?? solutions;
    }
    return {
      content: JSON.stringify([level, title, source, stable, actions]),
      affected,
      failures: (fields ?? []).filter(field => field.transient === false).flatMap(field =>
        Array.isArray(field.failure_targets)
          ? field.failure_targets.map(target => JSON.stringify([target.id, target.pid, target.created]))
          : [JSON.stringify(field)]),
    };
  };
  try {
    const before = classify(previous);
    const after = classify(next);
    return before.content !== after.content ||
      after.affected?.some(item => !before.affected?.includes(item)) ||
      after.failures.some(failure => !before.failures.includes(failure));
  } catch {
    return true;
  }
}

class MonitorWarningBar {
  constructor(root, state = MonitorWarningBar.initialState()) {
    this.root = root;
    this.entries = [];
    this.ready = false;
    this.state = state;
    this.lang = 'zh';
    this.localOperations = new Map();

    root.innerHTML = `
      <section class="monitor-warning" aria-label="警告">
        <div class="monitor-warning-row">
          <span class="monitor-warning-indicator" aria-hidden="true">!</span>
          <span class="monitor-welcome" hidden></span>
          <button type="button" class="monitor-warning-summary" aria-expanded="false" aria-controls="monitor-warning-details"></button>
          <span class="monitor-warning-count" hidden></span>
          <div class="monitor-warning-controls">
            <button type="button" data-warning-action="previous" hidden>‹</button>
            <button type="button" data-warning-action="next" hidden>›</button>
            <button type="button" data-warning-action="pause" hidden>Ⅱ</button>
            <button type="button" data-warning-action="close">×</button>
          </div>
        </div>
        <div id="monitor-warning-details" class="monitor-warning-details" hidden>
          <dl></dl>
          <section class="monitor-warning-solutions" aria-labelledby="monitor-warning-solutions-title" hidden>
            <h3 id="monitor-warning-solutions-title"></h3>
            <div class="monitor-warning-options"></div>
          </section>
        </div>
      </section>
      <dialog class="monitor-upgrade-dialog" aria-labelledby="monitor-upgrade-title">
        <h2 id="monitor-upgrade-title"></h2>
        <pre></pre>
        <form method="dialog"><button type="submit"></button><button type="submit" value="confirm"></button></form>
      </dialog>`;
    this.panel = root.querySelector('section');
    this.summary = root.querySelector('.monitor-warning-summary');
    this.welcome = root.querySelector('.monitor-welcome');
    this.indicator = root.querySelector('.monitor-warning-indicator');
    this.dialog = root.querySelector('dialog');
    this.count = root.querySelector('.monitor-warning-count');
    this.details = root.querySelector('.monitor-warning-details');
    this.fields = this.details.querySelector('dl');
    this.solutions = this.details.querySelector('.monitor-warning-solutions');
    this.options = this.solutions.querySelector('.monitor-warning-options');
    this.buttons = Object.fromEntries([...root.querySelectorAll('[data-warning-action]')]
      .map(button => [button.dataset.warningAction, button]));
    this.summary.onclick = () => {
      this.state.expanded = !this.state.expanded;
      this.render();
    };
    this.buttons.previous.onclick = () => this.move(-1);
    this.buttons.next.onclick = () => this.move(1);
    this.buttons.pause.onclick = () => {
      this.state.paused = !this.state.paused;
      this.render();
    };
    this.buttons.close.onclick = () => {
      this.state.closed = true;
      this.state.expanded = false;
      this.render();
    };
    this.panel.addEventListener('keydown', event => {
      if (event.key === 'Escape' && this.state.expanded) {
        this.state.expanded = false;
        this.render();
        this.summary.focus();
      }
    });
  }

  static initialState() {
    return {fingerprints: new Map(), current: null, closed: false, expanded: false, paused: false};
  }

  start() {
    if (this.timer) return;
    const rotate = () => {
      if (!this.root.isConnected) { this.stop(); return; }
      this.state.nextRotation = Date.now() + 6000;
      this.timer = setTimeout(rotate, 6000);
      if (this.root.hidden || document.hidden || this.state.expanded || this.state.paused || this.operationBusy ||
          matchMedia('(prefers-reduced-motion: reduce)').matches ||
          this.panel.matches(':hover, :focus-within')) return;
      this.move(1);
    };
    this.state.nextRotation ??= Date.now() + 6000;
    this.timer = setTimeout(rotate, Math.max(0, this.state.nextRotation - Date.now()));
  }

  stop() {
    clearTimeout(this.timer);
    this.timer = null;
  }

  reopen() {
    this.state.closed = false;
    this.render();
  }

  update(entries, lang, knownEntries = entries) {
    const content = JSON.stringify([entries, lang]);
    if (content === this.content) return;
    this.content = content;
    this.lang = lang;
    this.ready = entries !== null;
    entries ??= [];
    // Cached pages can still read this exact string format from session storage.
    const fingerprints = new Map((knownEntries ?? []).map(item => [
      item.id, JSON.stringify([item.level, item.title, item.source, item.fields, item.solutions]),
    ]));
    const added = entries.find(item => warningChanged(this.state.fingerprints.get(item.id), fingerprints.get(item.id), item.id));
    if (added && this.state.closed) {
      this.state.closed = false;
      this.state.current = added.id;
    }
    this.state.fingerprints = fingerprints;
    this.entries = entries;
    if (!entries.some(item => item.id === this.state.current)) {
      this.state.current = entries[0]?.id ?? null;
      this.state.expanded = false;
    }
    this.render();
  }

  move(step) {
    if (this.entries.length < 2) return;
    const index = this.entries.findIndex(item => item.id === this.state.current);
    this.state.current = this.entries[(index + step + this.entries.length) % this.entries.length].id;
    this.render();
  }

  render() {
    const index = this.entries.findIndex(item => item.id === this.state.current);
    this.root.hidden = this.state.closed || !this.ready;
    if (this.root.hidden) return;
    const item = this.entries[index];
    const text = ([zh, en]) => this.lang === 'en' ? en : zh;
    const phrase = (zh, en) => text([zh, en]);
    this.panel.dataset.level = item?.level ?? 'welcome';
    this.panel.setAttribute('aria-label', item ? phrase('警告', 'Warnings') : phrase('欢迎', 'Welcome'));
    this.welcome.hidden = Boolean(item);
    this.summary.hidden = this.indicator.hidden = !item;
    if (item) {
      const title = [item.source && text(item.source), text(item.title)].filter(Boolean).join(' · ');
      if (this.summary.textContent !== title) this.summary.textContent = title;
      this.summary.setAttribute('aria-expanded', String(this.state.expanded));
      this.summary.title = this.state.expanded ? phrase('收起详情', 'Hide details') : phrase('展开详情', 'Expand details');
    } else {
      this.welcome.textContent = phrase('欢迎使用 Learndl Monitor', 'Welcome to Learndl Monitor');
    }
    this.count.textContent = `${index + 1} / ${this.entries.length}`;
    this.count.hidden = this.entries.length < 2;
    const labels = {
      previous: phrase('上一条警告', 'Previous warning'),
      next: phrase('下一条警告', 'Next warning'),
      pause: this.state.paused ? phrase('继续轮播', 'Resume rotation') : phrase('暂停轮播', 'Pause rotation'),
      close: item ? phrase('关闭警告栏', 'Close warnings') : phrase('关闭欢迎语', 'Dismiss welcome message'),
    };
    for (const [action, button] of Object.entries(this.buttons)) {
      button.hidden = action !== 'close' && this.entries.length < 2;
      button.title = labels[action];
      button.setAttribute('aria-label', labels[action]);
    }
    this.buttons.pause.textContent = this.state.paused ? '▶' : 'Ⅱ';
    this.buttons.pause.setAttribute('aria-pressed', String(this.state.paused));
    this.details.hidden = !this.state.expanded;
    if (!this.state.expanded) return;
    this.renderSolutions(item);
    const detailsKey = JSON.stringify([item.id, this.lang, item.fields, item.sampled_at]);
    if (this.details.dataset.detailsKey === detailsKey) return;
    this.details.dataset.detailsKey = detailsKey;
    const fields = [...item.fields];
    if (item.sampled_at) {
      const stamp = new Date(item.sampled_at * 1000);
      fields.push({label: ['采样时间', 'Sampled at'], value: stamp.toLocaleString(this.lang === 'en' ? 'en-US' : 'zh-CN')});
    }
    const details = document.createDocumentFragment();
    for (const field of fields) {
      const term = document.createElement('dt');
      const value = document.createElement('dd');
      term.textContent = text(field.label);
      value.textContent = field.timestamp ? new Date(field.timestamp * 1000).toLocaleString(this.lang === 'en' ? 'en-US' : 'zh-CN')
        : Array.isArray(field.value) ? text(field.value) : String(field.value);
      details.append(term, value);
    }
    this.fields.replaceChildren(details);
  }

  renderSolutions(item) {
    const en = this.lang === 'en';
    const recent = this.submitted;
    const confirmed = recent && item.id === recent.warningId && !item.request &&
      (item.sampled_at ?? 0) < recent.updated_at ? recent : item?.request;
    const active = ['queued', 'running'].includes(confirmed?.phase);
    const offered = (item.solutions ?? (item.action ? [item.action] : []))
      .map(solution => typeof solution === 'string' ? legacyWarningSolutions.get(solution) : solution)
      .filter(solution => warningOperations.has(solution?.operation));
    const canRun = solution => this.localOperations.has(solution.operation)
      || (this.transport && ['version_patch', 'installation_preview'].includes(solution.operation));
    const actions = offered.filter(solution => canRun(solution) && !(active && solution.operation === 'version_patch'));
    const localOnly = offered.some(solution => !canRun(solution));
    const status = active ? (confirmed.phase === 'running' ? (en ? 'Upgrading' : '升级中') :
      (en ? 'Queued' : '已排队')) : '';
    this.solutions.hidden = !actions.length && !status && !localOnly;
    if (this.solutions.hidden) return;
    const inTerminal = this.terminalTarget && actions.some(action =>
      action.operation === 'remote_install' && JSON.stringify(action.target) === this.terminalTarget);
    const key = JSON.stringify([item.id, this.lang, actions, status, localOnly, Boolean(this.operationBusy), inTerminal]);
    if (this.solutions.dataset.content === key) return;
    this.solutions.dataset.content = key;
    this.solutions.querySelector('h3').textContent = en ? 'Solutions' : '解决方案';
    const options = document.createDocumentFragment();
    if (status) {
      const message = document.createElement('span');
      message.setAttribute('role', 'status');
      message.textContent = status;
      options.append(message);
    }
    if (localOnly) {
      const message = document.createElement('span');
      message.textContent = en ? 'Open Learndl Monitor on the host to handle this warning.' :
        '请在目标主机本机打开 Learndl Monitor 处理此警告。';
      options.append(message);
    }
    for (const solution of actions) {
      if (inTerminal && solution.operation === 'remote_install') {
        const note = document.createElement('span');
        note.setAttribute('role', 'status');
        note.textContent = en ? 'Check Mac Terminal. Waiting for server confirmation.' : '请查看 Mac 终端，等待服务器回执。';
        options.append(note);
        continue;
      }
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = solution.label[en ? 1 : 0];
      button.disabled = Boolean(this.operationBusy);
      button.onclick = () => this.handleOperation(solution, item.id);
      options.append(button);
    }
    this.options.replaceChildren(options);
  }

  showDialog(title, body, confirm) {
    this.dialog.querySelector('h2').textContent = title;
    this.dialog.querySelector('pre').textContent = body;
    const [cancel, accept] = this.dialog.querySelectorAll('button');
    cancel.textContent = confirm ? (this.lang === 'en' ? 'Cancel' : '取消') : (this.lang === 'en' ? 'Close' : '关闭');
    accept.hidden = !confirm;
    accept.textContent = confirm || '';
    this.dialog.returnValue = '';
    return new Promise(resolve => {
      this.dialog.addEventListener('close', () => resolve(this.dialog.returnValue === 'confirm'), {once:true});
      this.dialog.showModal();
    });
  }

  async handleOperation(solution, warningId) {
    const operation = this.localOperations.get(solution.operation);
    if (operation && !this.operationBusy) {
      this.operationBusy = true;
      this.render();
      try {
        await operation(solution.target);
        if (solution.operation === 'remote_install') {
          this.terminalTarget = JSON.stringify(solution.target);
          clearTimeout(this.terminalTimer);
          this.terminalTimer = setTimeout(() => {
            this.terminalTarget = null;
            this.render();
          }, 30000);
        }
        this.refreshFeed?.();
      } catch (error) {
        this.refreshFeed?.();
        await this.showDialog(this.lang === 'en' ? 'Operation failed' : '操作失败', error.message);
      } finally {
        this.operationBusy = false;
        this.render();
      }
      return;
    }
    if (!this.transport || this.operationBusy) return;
    const en = this.lang === 'en', t = (zh, english) => en ? english : zh;
    this.operationBusy = true;
    this.render();
    try {
      if (solution.operation === 'installation_preview') {
        const plan = await this.transport('installation', null, this.lang);
        const impact = plan.impact;
        const waiting = impact?.mode === 'exclusive'
          ? (impact.groups?.length ? impact.groups.join(', ') : t('全局独占', 'Global exclusive admission'))
          : t('可在线处理', 'Can apply online');
        const details = Object.entries(plan.changes || {}).map(([file, diff]) => {
          const action = plan.differences?.[file]?.action;
          const label = {
            publish_config:t('发布配置', 'Publish configuration'), install:t('修复主机安装', 'Repair host installation'),
            repair_copy:t('修复安装副本', 'Repair installed copy'), verify_protocol:t('验证调度协议', 'Verify scheduling protocol'),
            record_installation:t('更新安装记录', 'Update installation record'), resolve_conflicts:t('处理冲突', 'Resolve conflicts'),
          }[action];
          return [label, file, diff].filter(Boolean).join('\n');
        });
        await this.showDialog(t('调度与 Watchdog 安装', 'Scheduling and Watchdog installation'), [
          plan.host, plan.status?.label?.[en ? 1 : 0], plan.status?.reason, plan.error,
          ...(details.length ? [waiting, ...(impact?.reasons || []), ...details, plan.preview, plan.defer]
            : [plan.error ? plan.preview : t('当前实时预览无待处理差异', 'Live preview found no pending changes')]),
        ].filter(Boolean).join('\n\n'));
        return;
      }
      const plan = await this.transport('preview', null, this.lang);
      if (plan.request) {
        this.submitted = {...plan.request, warningId};
        this.refreshFeed?.();
        return;
      }
      const title = t('确认本机数据升级', 'Confirm local data upgrade');
      if (!plan.action) {
        const detail = {
          watchdog_not_configured:t('服务器维护通道尚未启用。', 'The server maintenance channel is not configured.'),
          watchdog_host_unsupported:t('本机已安装调度，但 Git 维护通道只在平台服务器执行升级。请在本机终端核对版本补丁。', 'Scheduling is installed here, but the Git maintenance worker runs upgrades only on the platform server. Review the version patch in the local terminal.'),
          watchdog_stale:t('服务器维护 worker 状态过期，请检查服务器的维护定时器。', 'The server maintenance worker has not checked in. Check its timer.'),
        }[plan.blocker] || t('升级状态已变化，请查看最新警告。', 'The upgrade status changed. Check the latest warning.');
        await this.showDialog(title, detail);
        this.refreshFeed?.();
        return;
      }
      if (plan.action !== solution.id) {
        await this.showDialog(title, t('升级状态已变化，请重新查看警告。', 'The upgrade status changed. Review the warning again.'));
        this.refreshFeed?.();
        return;
      }
      const confirm = plan.action === 'retry' ? t('重试此补丁', 'Retry this patch') : t('确认升级', 'Confirm upgrade');
      const body = [
        plan.host, plan.applied + ' → ' + plan.target,
        t('待处理补丁 ', 'Patches remaining ') + plan.remaining,
        plan.remaining === 0 && t('本次只更新版本记录。', 'This only updates the recorded data version.'),
        plan.patch, plan.reason, plan.log,
        plan.mode === 'watchdog' ? t('由服务器维护 worker 在空闲时执行。', 'The server maintenance worker will run this when idle.')
          : t('如有任务运行，本机会等到空闲后执行。', 'If work is active, the desktop will wait for an idle window.'),
      ].filter(Boolean).join('\n');
      if (await this.showDialog(title, body, confirm)) {
        this.submitted = {...await this.transport('submit', plan.id, this.lang), warningId};
        this.refreshFeed?.();
      }
    } catch (error) {
      await this.showDialog(t('无法提交维护操作', 'Maintenance operation unavailable'), error.message);
    } finally {
      this.operationBusy = false;
      this.render();
    }
  }
}

async function monitorUpgradeRequest(path, token, lang, body) {
  const en = lang === 'en';
  const headers = {Authorization:'Bearer ' + token};
  if (body) headers['Content-Type'] = 'application/json';
  const response = await fetch(path, {headers, cache:'no-store', signal:AbortSignal.timeout(25000),
    method:body ? 'POST' : 'GET', body:JSON.stringify(body)});
  const data = await response.json().catch(() => null);
  if (response.ok && data && typeof data === 'object' && !Array.isArray(data)) return data;
  if (response.status === 404 && path.startsWith('/api/upgrade')) {
    throw Error(en ? 'The running console does not support upgrade requests yet. Restart Learndl Monitor and try again.' :
      '当前运行的控制台尚不支持升级请求。请重启 Learndl Monitor 控制台后重试。');
  }
  if (data?.error) throw Error(data.error);
  throw Error(en ? `The console returned an unexpected response (HTTP ${response.status}).` :
    `控制台返回了异常响应（HTTP ${response.status}）。`);
}

function upgradeTransport(service) {
  return async (operation, id, lang) => {
    if (!service) {
      const path = operation === 'installation' ? '/api/upgrade/installation' : '/api/upgrade';
      const token = document.querySelector('meta[name="console-token"]').content;
      return monitorUpgradeRequest(path, token, lang, operation === 'submit' ? {id} : undefined);
    }
    const bridge = new URL('/service-restart', location.origin);
    bridge.port = service.consolePort;
    return new Promise((resolve, reject) => {
      const frame = document.createElement('iframe');
      frame.hidden = true;
      frame.title = lang === 'en' ? 'Monitor maintenance' : 'Monitor 维护';
      frame.src = bridge.href;
      const timeout = setTimeout(() => finish({error:lang === 'en' ?
        'The console did not respond. Check the warning before submitting again.' : '控制台未响应，请先查看警告状态再重新提交。'}), 32000);
      function finish(data) {
        clearTimeout(timeout);
        window.removeEventListener('message', receive);
        frame.remove();
        if (data.error) reject(Error(data.error));
        else resolve(data.result);
      }
      function receive(event) {
        if (event.origin === bridge.origin && event.source === frame.contentWindow &&
            event.data?.type === 'monitor-upgrade-result') finish(event.data);
      }
      window.addEventListener('message', receive);
      frame.onload = () => frame.contentWindow.postMessage({
        type:'monitor-upgrade', operation, id, service:service.service, pid:Number(service.pid), lang,
      }, bridge.origin);
      document.body.append(frame);
    });
  };
}

function mountNativeWarnings(root) {
  const bar = new MonitorWarningBar(root);
  if (document.documentElement.dataset.monitorRole === 'admin' && location.hostname === '127.0.0.1') {
    const service = document.querySelector('.service-restart')?.dataset;
    if (service || document.querySelector('meta[name="console-token"]')) bar.transport = upgradeTransport(service);
  }
  bar.refreshFeed = () => getWarnings(true);
  let common = null, byTab = new Map(), activeTab = location.pathname;
  let request, pollTimer, nextPoll = 0, refreshQueued = false;
  let polling = false;
  const render = () => {
    // A known service warning can be shown while the common feed is loading.
    const specific = byTab.get(activeTab) ?? [];
    const entries = common === null ? (specific.length ? specific : null) : [...common, ...specific];
    bar.update(entries, document.documentElement.lang, [...(common ?? []), ...Array.from(byTab.values()).flat()]);
  };
  const schedule = () => {
    clearTimeout(pollTimer);
    if (polling && !document.hidden && !request) pollTimer = setTimeout(getWarnings, Math.max(0, nextPoll - Date.now()));
  };
  const getWarnings = async (manual = false) => {
    if (!polling || document.hidden) return;
    if (request) {
      if (manual === true) refreshQueued = true;
      return;
    }
    nextPoll = Date.now() + 15000;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 6000);
    try {
      const tokenMeta = root.dataset.tokenMeta;
      const token = tokenMeta ? document.querySelector(`meta[name="${tokenMeta}"]`)?.content : root.dataset.token;
      request = fetch(root.dataset.url || '/api/warnings', {
        headers: token ? {Authorization: 'Bearer ' + token} : {},
        cache: 'no-store',
        signal: controller.signal,
      });
      const response = await request;
      if (!response.ok) return;
      const data = await response.json();
      if (!Array.isArray(data.warnings)) return;
      common = data.warnings;
      render();
    } catch {
      // Keep the last successful snapshot until the next refresh.
    } finally {
      clearTimeout(timeout);
      request = null;
      if (refreshQueued) {
        refreshQueued = false;
        getWarnings();
      } else schedule();
    }
  };

  // Task and library tabs can load a new document on the same service.
  // Hand it the current display and polling deadline, scoped to this browser tab.
  if (root.hasAttribute('data-warning-tabs')) {
    const key = 'learndl-warning-tabs';
    const instance = [root.dataset.warningTabs, document.documentElement.dataset.monitorRole,
      document.querySelector('.service-restart')?.dataset.pid].join('/');
    const restore = () => {
      try {
        const saved = JSON.parse(sessionStorage.getItem(key));
        sessionStorage.removeItem(key);
        if (saved?.instance !== instance) return;
        common = saved.common;
        byTab = new Map(saved.byTab);
        nextPoll = saved.nextPoll;
        bar.state = {...saved.state, fingerprints:new Map(saved.state.fingerprints)};
        bar.content = undefined;
        render();
      } catch { /* A fresh page also works with browser storage disabled. */ }
    };
    window.addEventListener('pagehide', () => {
      try {
        sessionStorage.setItem(key, JSON.stringify({instance, common, byTab:[...byTab],
          nextPoll:common === null ? 0 : nextPoll, state:{...bar.state, fingerprints:[...bar.state.fingerprints]}}));
      } catch { /* Browser storage can be unavailable. */ }
    });
    const navigation = performance.getEntriesByType('navigation')[0]?.type;
    if (navigation === 'back_forward' || (navigation === 'navigate' && document.referrer.startsWith(location.origin + '/'))) restore();
    window.addEventListener('pageshow', event => {
      if (!event.persisted) return;
      bar.stop();
      restore();
      bar.start();
      schedule();
    });
  }
  window.monitorWarnings = {
    refresh() { getWarnings(true); },
    registerAction(name, callback) {
      bar.localOperations.set(name, callback);
      bar.render();
    },
    setSpecific(entries, tab = location.pathname) {
      activeTab = tab;
      byTab.set(tab, entries);
      render();
    },
  };
  new MutationObserver(render).observe(document.documentElement, {attributes: true, attributeFilter: ['lang']});
  document.addEventListener('click', event => {
    if (!event.target.closest('[data-monitor-icon="refresh"]')) return;
    bar.reopen();
    getWarnings(true);
  }, true);
  document.addEventListener('visibilitychange', schedule);
  bar.start();
  const startPolling = () => requestAnimationFrame(() => requestAnimationFrame(() => {
    polling = true;
    schedule();
  }));
  if (root.hasAttribute('data-warning-after-services') && root.dataset.servicesReady !== 'true') {
    root.addEventListener('monitor-console-services-ready', startPolling, {once:true});
  } else startPolling();
  window.dispatchEvent(new Event('monitor-warnings-ready'));
}

const nativeWarningRoot = document.getElementById('monitor-warning-root');
if (nativeWarningRoot) mountNativeWarnings(nativeWarningRoot);
