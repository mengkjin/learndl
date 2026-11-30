/* Warning presentation shared by the native toolbar and the Streamlit adapter. */
class MonitorWarningBar {
  constructor(root, state = MonitorWarningBar.initialState()) {
    this.root = root;
    this.entries = [];
    this.ready = false;
    this.state = state;
    this.lang = 'zh';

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
        <div id="monitor-warning-details" class="monitor-warning-details" hidden></div>
      </section>`;
    this.panel = root.querySelector('section');
    this.summary = root.querySelector('.monitor-warning-summary');
    this.welcome = root.querySelector('.monitor-welcome');
    this.indicator = root.querySelector('.monitor-warning-indicator');
    this.count = root.querySelector('.monitor-warning-count');
    this.details = root.querySelector('.monitor-warning-details');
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
      if (this.root.hidden || document.hidden || this.state.expanded || this.state.paused ||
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
    // Advancing sample timestamps never reopens a dismissed message.
    const fingerprints = new Map((knownEntries ?? []).map(item => [
      item.id, JSON.stringify([item.level, item.title, item.source, item.fields]),
    ]));
    const added = entries.find(item => this.state.fingerprints.get(item.id) !== fingerprints.get(item.id));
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
    const detailsKey = JSON.stringify([item.id, this.lang, item.fields, item.sampled_at]);
    if (this.details.dataset.detailsKey === detailsKey) return;
    this.details.dataset.detailsKey = detailsKey;
    const fields = [...item.fields];
    if (item.sampled_at) {
      const stamp = new Date(item.sampled_at * 1000);
      fields.push({label: ['采样时间', 'Sampled at'], value: stamp.toLocaleString(this.lang === 'en' ? 'en-US' : 'zh-CN')});
    }
    const details = document.createElement('dl');
    for (const field of fields) {
      const term = document.createElement('dt');
      const value = document.createElement('dd');
      term.textContent = text(field.label);
      value.textContent = Array.isArray(field.value) ? text(field.value) : String(field.value);
      details.append(term, value);
    }
    this.details.replaceChildren(details);
  }
}

function mountNativeWarnings(root) {
  const bar = new MonitorWarningBar(root);
  let common = null, byTab = new Map(), activeTab = location.pathname;
  let request, pollTimer, nextPoll = 0, refreshQueued = false;
  const render = () => {
    // A known service warning can be shown while the common feed is loading.
    const specific = byTab.get(activeTab) ?? [];
    const entries = common === null ? (specific.length ? specific : null) : [...common, ...specific];
    bar.update(entries, document.documentElement.lang, [...(common ?? []), ...Array.from(byTab.values()).flat()]);
  };
  const schedule = () => {
    clearTimeout(pollTimer);
    if (!document.hidden && !request) pollTimer = setTimeout(getWarnings, Math.max(0, nextPoll - Date.now()));
  };
  const getWarnings = async (manual = false) => {
    if (document.hidden) return;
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
  requestAnimationFrame(() => requestAnimationFrame(schedule));
  window.dispatchEvent(new Event('monitor-warnings-ready'));
}

const nativeWarningRoot = document.getElementById('monitor-warning-root');
if (nativeWarningRoot) mountNativeWarnings(nativeWarningRoot);
