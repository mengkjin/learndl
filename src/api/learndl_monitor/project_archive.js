/* Project Console tabs and shared service controls. */
function experimentName(row) {
  const parts = (row.archive_source || row.display_source || row.source || '').split(/[\\/]/).filter(Boolean);
  const build = parts.findIndex(part => /^build\d{8}\./.test(part));
  const results = parts.lastIndexOf('results');
  const model = parts.findLast(part => /^(?:st@)?(?:nn|boost|factor|linear)@/.test(part));
  const name = (build > 0 && parts[build - 1])
    || (results > 0 && parts.includes('models') && parts[results - 1]) || model || parts.at(-1);
  return name?.replace(/\.(?:zip|sqlite3?|db)$/i, '') || row.kind + ' · ' + row.pid;
}

function readyServiceIdentity(service) {
  if (!service?.pid || !service.url || !['running', 'scanning'].includes(service.state)) return null;
  return JSON.stringify([service.pid, service.created, service.url]);
}

function createProjectArchive({api, language, token, mailOrigin, catalog, mountTaskDashboard, onSettings, onManagement}) {
  const find = id => document.getElementById(id);
  const guest = document.documentElement.dataset.monitorRole === 'guest';
  const tr = (zh, en) => language() === 'zh' ? zh : en;
  const managementKey = 'project-status';
  const tabKey = key => key === 'instances' ? managementKey : key;
  const titles = {
    ...Object.fromEntries(Object.entries(catalog.views).map(([key, view]) => [key, view.title])),
    [managementKey]: ['项目管理', 'Project Management'],
    settings: ['设置', 'Settings'],
  };
  const serviceIds = Object.fromEntries(Object.entries(catalog.views).map(([key, view]) => [key, view.id]));
  const serviceTabs = Object.keys(serviceIds);
  const pages = new Map(), stoppedTabs = new Set();
  let selected = '', availableInstances;
  let consoleInstance = catalog.console_instance, reloadingConsole = false;
  const tabStorage = 'learndl-archive-tabs-' + (guest ? 'guest' : 'admin');
  const managementPage = {key:managementKey, panel:find('archive-project-management')};
  const versions = find('archive-versions'), watchdog = find('archive-watchdog');
  const modelStatus = new Map(), modelOperations = new Map(), savedModels = new Map();
  const settings = createArchiveSettings({api,tr,serviceIds,titles,guest,preferences:catalog.preferences,changed:labels});
  const taskModes = new Map(), mailStates = new Map();
  const toolbarHelp = {
    'project-status-toggle': ['查看计算机状态、管理实例和维护服务', 'Check computer status, manage instances, and maintain services'],
    'settings-toggle': ['打开项目控制台设置', 'Open Project Console settings'],
    'refresh-page': ['刷新当前标签和服务状态', 'Refresh the current tab and service status'],
  };
  let taskMode = 'running';
  const recent = [];
  const tooltip = find('archive-tab-tooltip');
  const hideTooltip = () => { tooltip.hidden = true; };
  const titleObserver = new ResizeObserver(entries => {
    requestAnimationFrame(() => {
      for (const {target} of entries) {
        if (!target.isConnected) continue;
        const distance = Math.max(0, target.firstElementChild.offsetWidth - target.clientWidth);
        target.classList.toggle('overflows', distance > 0);
        target.style.setProperty('--pan-end', -distance + 'px');
        target.style.setProperty('--pan-duration', Math.max(4, distance / 25 + 2) + 's');
      }
    });
  });
  function showTooltip(tab, title) {
    const bounds = tab.getBoundingClientRect();
    tooltip.textContent = title;
    tooltip.hidden = false;
    tooltip.style.left = Math.max(8, Math.min(bounds.left, document.documentElement.clientWidth - tooltip.offsetWidth - 8)) + 'px';
    tooltip.style.top = bounds.bottom + 4 + 'px';
  }
  let preference = localStorage.getItem('learndl-model-preview-layout') || 'below';
  const button = (text, handler) => {
    const node = document.createElement('button');
    node.type = 'button';
    node.textContent = text;
    node.onclick = handler;
    return node;
  };
  const frameFor = name => {
    const frame = document.createElement('iframe');
    frame.className = 'archive-frame';
    frame.title = name;
    return frame;
  };
  const kindName = kind => kind === 'tensorboard' ? 'TensorBoard' : 'Optuna';
  const sourceKey = row => row.kind + ':' + (row.archive_source || row.source || row.pid);
  const matches = (a, b) => a?.pid === b?.pid && a?.created === b?.created && a?.kind === b?.kind;
  const tabTitle = page => titles[page.key] ? tr(...titles[page.key]) : kindName(page.kind);
  function route() {
    const path = location.pathname.slice(1);
    const savedKey = tabKey(history.state?.archiveTab ?? ([...serviceTabs,'settings'].includes(path) ? path : managementKey));
    const key = typeof savedKey === 'string' && savedKey.includes(':') && !pages.has(savedKey) ? managementKey : savedKey;
    if (path === 'instances' || key !== savedKey) {
      history.replaceState({...history.state, archiveTab:key}, '', '/' + managementKey + location.search + location.hash);
    }
    return {key, query:location.search};
  }
  function loadManagement(force = false) {
    if (!managementPage.panel.hidden && !document.hidden) return managementPage.catalog?.load(force);
  }
  function saveTabs() {
    try {
      const tabs = [...pages.values()].map(({key, query, kind, name, identity}) => ({key, query, kind, name, identity}));
      sessionStorage.setItem(tabStorage, JSON.stringify({tabs, recent}));
    } catch { /* The current page can still manage tabs when browser storage is unavailable. */ }
  }
  function restoreTabs() {
    let stored;
    try { stored = JSON.parse(sessionStorage.getItem(tabStorage)); }
    catch { return; }
    if (!Array.isArray(stored?.tabs)) return;
    for (const tab of stored.tabs) {
      const {key:storedKey, query, kind, name, identity} = tab || {};
      const key = tabKey(storedKey);
      if (typeof key !== 'string' || pages.has(key) || guest && key === 'manage') continue;
      if (key === managementKey) pages.set(key, managementPage);
      else if (serviceTabs.includes(key)) {
        createPage(key, {query:typeof query === 'string' && query.startsWith('?') ? query : '', viewState:{}});
      } else if (key === 'settings') createPage(key);
      else if ((kind === 'tensorboard' || kind === 'optuna') && key.startsWith(kind + ':') && typeof name === 'string') {
        createPage(key, {kind, name, identity:typeof identity === 'string' ? identity : key});
      }
    }
    const order = Array.isArray(stored.recent) ? stored.recent.map(tabKey).filter(key => pages.has(key)) : [];
    recent.push(...new Set(order.reverse()));
    recent.reverse();
  }
  function createPage(key, options = {}) {
    const panel = document.createElement('section');
    const page = {key, panel, ...options};
    panel.hidden = true;
    panel.setAttribute('role', 'tabpanel');
    find('archive-pages').append(panel);
    pages.set(key, page);
    return page;
  }
  function show(key, {query, push = true, open = false} = {}) {
    if (guest && key === 'manage') return;
    if (open) stoppedTabs.delete(key);
    if (stoppedTabs.has(key)) {
      key = pages.has(managementKey) ? managementKey : selected === key ? '' : selected;
      if (!push) history.replaceState({archiveTab:key}, '', key ? '/' + key + (pages.get(key)?.query || '') : '/');
    }
    const model = serviceTabs.includes(key);
    let page = pages.get(key);
    const missing = !page;
    if (key === managementKey && !page) {
      page = managementPage;
      pages.set(key, page);
    }
    if (key === 'settings' && !page) page = createPage(key);
    if (model && !page) page = createPage(key, {
      query:savedModels.get(key)?.query || '',
      viewState:savedModels.get(key)?.viewState || {},
    });
    if (!page) key = '';
    const previous = pages.get(selected);
    const switched = selected !== key;
    const changedQuery = model && query !== undefined && page.query !== query;
    if (switched || changedQuery) {
      if (previous?.view && !previous.view.hidden) previous.catalog?.save?.();
      if (previous) previous.scroll = scrollY;
      if (previous?.key === 'tasks') previous.catalog?.setActive(false);
    }
    if (changedQuery) {
      if (key === 'mail') {
        mailStates.set(page.query, page.viewState);
        page.viewState = mailStates.get(query) || {};
      } else {
        page.viewState = {...page.viewState, active:'', activeModel:'', activeBuild:null, scroll:0};
      }
      page.query = query;
      page.scroll = 0;
      if (key === 'tasks') {
        page.catalog = null;
      } else {
        page.catalog?.dispose?.();
        page.catalog = null;
        page.view?.remove();
        page.view = null;
      }
    }
    if (push && (switched || changedQuery)) {
      const path = page?.kind ? managementKey : key;
      history.pushState({archiveTab:key}, '', '/' + path + (model ? page.query : ''));
    }
    selected = key;
    if (recent.includes(key)) recent.splice(recent.indexOf(key), 1);
    if (key) recent.push(key);
    saveTabs();
    for (const item of pages.values()) item.panel.hidden = item.key !== key;
    drawTabs();
    if (key === 'settings') {
      if (!page.panel.children.length) {
        page.panel.append(find('archive-settings-template').content.cloneNode(true));
        onSettings();
      }
      bindSettings();
    }
    if (key === managementKey) {
      if (!page.catalog) {
        const remoteResearch = mountRemoteResearch(find('archive-remote-research'), {api, language:language()});
        const options = {api, language:language(), overview:find('archive-host-overview'),
          overviewHeading:find('archive-host-overview-heading'),
          compute:find('archive-compute'), computeHeading:find('archive-compute-heading'),
          computeContent:find('archive-compute-content'), remoteResearch,
          showTasks:computer => show('tasks', {query:'?' + new URLSearchParams({computer}), open:true}),
          showDetails:target => {
            const section = find(target);
            section.open = true;
            section.scrollIntoView({block:'start'});
          }};
        const versionStatus = mountArchiveProjectStatus(find('archive-version-status'), options);
        const watchdogStatus = mountArchiveWatchdogStatus(find('archive-watchdog-status'), options);
        page.catalog = {
          load:force => Promise.all([versionStatus.load(force), watchdog.open && watchdogStatus.load(force)]),
          display:lang => { versionStatus.display(lang); watchdogStatus.display(lang); remoteResearch.display(lang); },
        };
      }
      loadManagement();
      onManagement();
    }
    if (model) {
      drawModelPage(page);
      const state = modelStatus.get(key);
      if ((open || missing) && (!state || state.state === 'stopped')) operateModel(key, 'start');
    }
    if (page?.kind) restoreExperiment(page);
    if (key === 'tasks') page.catalog?.setActive(true);
    if (switched || changedQuery) scrollTo(0, page?.scroll || page?.viewState?.scroll || 0);
    drawWarnings();
  }
  function moveTab(key, offset) {
    const order = [...pages.entries()];
    const index = order.findIndex(([id]) => id === key);
    const next = index + offset;
    if (index < 0 || next < 0 || next >= order.length) return;
    const [entry] = order.splice(index, 1);
    order.splice(next, 0, entry);
    pages.clear();
    for (const [id, page] of order) pages.set(id, page);
    saveTabs();
    drawTabs();
    find('archive-tabs').querySelector('[aria-selected="true"]')?.focus({preventScroll:true});
  }
  function drawTabs() {
    const bar = find('archive-tabs');
    const focused = document.activeElement?.dataset.archiveTab;
    const scroll = bar.scrollLeft;
    hideTooltip();
    titleObserver.disconnect();
    bar.replaceChildren();
    bar.hidden = !pages.size;
    const order = [...pages.values()];
    for (const [index, page] of order.entries()) {
      const group = document.createElement('span');
      const tab = button(tabTitle(page), () => show(page.key));
      tab.dataset.archiveTab = page.key;
      tab.setAttribute('role', 'tab');
      tab.setAttribute('aria-selected', String(page.key === selected));
      tab.title = page.name || tab.textContent;
      const selectedTab = page.key === selected;
      tab.tabIndex = selectedTab ? 0 : -1;
      tab.onkeydown = event => {
        if (event.key === 'Escape') { hideTooltip(); return; }
        const tabs = [...bar.querySelectorAll('[role=tab]')];
        const index = tabs.indexOf(tab);
        const steps = {ArrowRight:1, ArrowLeft:-1, Home:-index, End:tabs.length-1-index};
        if (!Object.hasOwn(steps, event.key)) return;
        event.preventDefault();
        const next = tabs[(index + steps[event.key] + tabs.length) % tabs.length].dataset.archiveTab;
        show(next);
        [...bar.querySelectorAll('[role=tab]')].find(item => item.dataset.archiveTab === next)?.focus();
      };
      group.append(tab);
      if (page.name) {
        group.classList.add('experiment-tab');
        const type = document.createElement('span'), name = document.createElement('span');
        const fullKind = kindName(page.kind);
        type.textContent = page.kind === 'tensorboard' ? 'T' : 'O';
        type.title = fullKind;
        name.className = 'experiment-tab-name';
        const text = document.createElement('span');
        text.textContent = page.name;
        name.append(text);
        titleObserver.observe(name);
        const title = fullKind + ' · ' + page.name;
        tab.title = title;
        tab.setAttribute('aria-label', title);
        tab.onpointerenter = event => { if (event.pointerType !== 'touch') showTooltip(tab, title); };
        tab.onfocus = () => showTooltip(tab, title);
        tab.onpointerleave = tab.onblur = hideTooltip;
        tab.replaceChildren(type, name);
      }
      if (selectedTab && order.length > 1) {
        for (const [offset, text] of [[-1, '‹'], [1, '›']]) {
          if (!order[index + offset]) continue;
          const move = button(text, () => moveTab(page.key, offset));
          move.className = 'move-tab';
          move.title = offset < 0 ? tr('左移标签', 'Move tab left') : tr('右移标签', 'Move tab right');
          move.setAttribute('aria-label', move.title);
          group.append(move);
        }
      }
      const close = button('×', () => closeTab(page));
      close.className = 'close-tab';
      close.setAttribute('aria-label', tr('关闭标签 ', 'Close tab ') + (tab.getAttribute('aria-label') || tab.textContent));
      group.append(close);
      bar.append(group);
    }
    bar.scrollLeft = scroll;
    const current = [...bar.querySelectorAll('[role=tab]')].find(tab => tab.dataset.archiveTab === selected);
    if (current) {
      const item = current.parentElement.getBoundingClientRect(), viewport = bar.getBoundingClientRect();
      if (item.left < viewport.left) bar.scrollLeft += item.left - viewport.left;
      if (item.right > viewport.right) bar.scrollLeft += item.right - viewport.right;
    }
    if (focused) (Array.from(bar.querySelectorAll('[role=tab]')).find(tab => tab.dataset.archiveTab === focused) || current)
      ?.focus({preventScroll:true});
  }
  function closeTab(page, fallback) {
    if (serviceTabs.includes(page.key)) {
      if (page.key === selected && page.view && !page.view.hidden) page.catalog?.save?.();
      if (page.key === 'mail') mailStates.set(page.query,page.viewState);
      savedModels.set(page.key, {query:page.query, viewState:page.viewState});
      page.catalog?.setActive?.(false);
      page.catalog?.dispose?.();
    }
    page.connection = null;
    pages.delete(page.key);
    const recentIndex = recent.indexOf(page.key);
    if (recentIndex !== -1) recent.splice(recentIndex, 1);
    if (page.key === managementKey) {
      if (selected === page.key) page.scroll = scrollY;
      page.panel.hidden = true;
    } else {
      page.panel.remove();
    }
    if (selected === page.key) show(pages.has(fallback) ? fallback : recent.at(-1) || '');
    else {
      saveTabs();
      drawTabs();
    }
  }
  function closeStopped(rows) {
    for (const row of rows) {
      const key = serviceTabs.find(view => serviceIds[view] === row.id);
      if (key) {
        const state = modelStatus.get(key);
        if (state?.pid && (state.pid !== row.pid || state.created !== row.created)) continue;
        if (['start','restart'].includes(modelOperations.get(key))) continue;
        stoppedTabs.add(key);
        const page = pages.get(key);
        if (page) closeTab(page, managementKey);
      } else if (row.kind) {
        for (const page of pages.values()) {
          if (page.instance && matches(page.instance, row)) closeTab(page, managementKey);
        }
      }
    }
  }
  function message(page, text, retry) {
    const status = document.createElement('div');
    status.className = 'archive-connector';
    const label = document.createElement('div');
    label.setAttribute('role', 'status');
    label.textContent = text;
    status.append(label);
    if (retry) status.append(button(tr('重试', 'Retry'), retry));
    page.frame = null;
    page.panel.replaceChildren(status);
  }
  const serviceStates = {
    running:['运行中', 'Running'], starting:['启动中', 'Starting'], restarting:['重启中', 'Restarting'],
    scanning:['扫描中', 'Scanning'], stopped:['已停止', 'Stopped'], stopping:['正在停止', 'Stopping'], unavailable:['未就绪', 'Not ready'],
  };
  const serviceProgress = {start:'starting', stop:'stopping', restart:'restarting'};
  const stateLabel = state => tr(...(serviceStates[state] || ['正在检查', 'Checking']));
  async function operateModel(key, operation, {wait = false, target} = {}) {
    if (modelOperations.has(key)) return;
    const previous = modelStatus.get(key) || {};
    modelOperations.set(key, operation);
    modelStatus.set(key, {...previous, state:serviceProgress[operation], error:''});
    drawModelPage(pages.get(key));
    try {
      const {service} = await api('action', {action:'model_service', view:key, operation,
        pid:target?.pid ?? previous.pid, created:target?.created ?? previous.created});
      modelStatus.set(key, service);
      if (wait) {
        const deadline = Date.now() + 75000;
        while (Object.values(serviceProgress).includes(modelStatus.get(key).state)) {
          if (Date.now() >= deadline) throw Error(tr('等待服务超时。','Timed out waiting for the service.'));
          await new Promise(resolve => setTimeout(resolve, 650));
          const status = await api('status');
          modelStatus.set(key, status.model_services.find(row => row.id === serviceIds[key]));
        }
        if (modelStatus.get(key).error) throw Error(modelStatus.get(key).error);
      }
    } catch (error) {
      modelStatus.set(key, {...previous, error:error.message});
      if (wait) throw error;
    } finally {
      modelOperations.delete(key);
      drawModelPage(pages.get(key));
      drawWarnings();
    }
  }
  function drawModelPage(page) {
    if (!page) return;
    const state = modelStatus.get(page.key) || {};
    if (!page.status) {
      page.status = document.createElement('div');
      page.status.className = 'archive-connector';
      page.status.setAttribute('role', 'status');
      page.panel.append(page.status);
    }
    const worker = readyServiceIdentity(state);
    const ready = Boolean(worker);
    const replaced = ready && page.workerIdentity && page.workerIdentity !== worker;
    if (ready) page.workerIdentity = worker;
    if (replaced && ['preview','compare'].includes(page.key) && page.catalog) {
      page.catalog.save();
      page.catalog.dispose();
      page.view.remove();
      page.catalog = page.view = null;
    }
    if (page.key === 'storage' && page.catalog && (replaced || ready && page.worker !== state.url)) {
      page.catalog.dispose();
      page.view.remove();
      page.catalog = page.view = null;
      page.reportWarnings = [];
    }
    page.status.hidden = ready;
    if (page.view) page.view.hidden = !ready;
    if (!ready) {
      if (page.key === 'tasks') page.catalog?.setActive(false);
      page.status.textContent = [stateLabel(state.state), state.error].filter(Boolean).join(' · ');
      if (!state.pid && (state.state === 'stopped' || state.error)) {
        page.status.append(button(tr('启动', 'Start'), () => operateModel(page.key, 'start')));
      }
      return;
    }
    if (page.key === 'tasks' && ready) {
      if (!page.view) {
        page.view = document.createElement('div');
        page.panel.append(page.view);
      }
      bindTask(page);
      if (replaced) page.catalog.load();
      return;
    }
    if (!page.catalog) {
      page.view = document.createElement('div');
      if (page.key === 'storage') {
        page.worker = state.url;
        const root = page.view.attachShadow({mode:'open'});
        root.append(find('storage-template').content.cloneNode(true));
        page.panel.append(page.view);
        page.catalog = mountStorageInsights(root, {
          base:monitorNavigation.address(state.url), api, lang:language(),
          reportWarnings(entries) { page.reportWarnings = entries; if (selected === 'storage') drawWarnings(); },
        });
        page.catalog.load();
        return;
      }
      page.view.className = 'artifact-library';
      if (page.key === 'mail') {
        bindMail(page);
        return;
      }
      page.view.append(find(page.key === 'manage' ? 'model-management-template' : 'model-preview-template').content.cloneNode(true));
      const management = page.view.querySelector('#management');
      if (management) management.hidden = false;
      page.panel.append(page.view);
      if (page.key === 'compare') {
        page.catalog = mountModelCompare(page.view, {token, language:language(), state:page.viewState, guest});
        page.catalog.load();
        return;
      }
      page.catalog = mountArtifactLibrary(page.view, {managing:page.key === 'manage',
        prefix:'/api/model/' + page.key + '/', token, other:mailOrigin, query:page.query,
        state:page.viewState, layout:preference, language:language(),
        goTo:query => show('preview', {query, open:true}),
        related:run => show('mail', {query:'?'+new URLSearchParams({run}), open:true}),
        openExperiment:(kind, id, name) => launch(kind, id, () => api('action', {action:'start_model', kind, id}), {model:true, name}),
      });
      const scroll = page.scroll || page.viewState.scroll || 0;
      page.catalog.load().then(() => {
        if (scroll && pages.get(selected) === page) scrollTo(0, scroll);
      });
    } else if (replaced) {
      page.catalog.load(page.key === 'manage');
    }
  }
  function taskView(mode, query = '') {
    if (taskModes.has(mode)) return taskModes.get(mode);
    function clone(id) {
      const host = document.createElement('div');
      host.className = 'archive-task-shadow';
      const shadow = host.attachShadow({mode:'open'});
      shadow.append(find(id).content.cloneNode(true));
      return {host,shadow};
    }
    const view = clone('archive-task-template'), options = clone('archive-task-settings-template');
    const dashboard = mountTaskDashboard(view.shadow, {
      settings:options.shadow, token, mode, query, native:true, language:language(),
      reportWarnings(entries) {
        const page = pages.get('tasks');
        if (!page || page.catalog !== dashboard) return;
        page.reportWarnings = entries;
        if (selected === 'tasks') drawWarnings();
      },
      setComputerQuery(computer) {
        const page = pages.get('tasks');
        const params = new URLSearchParams(page.query);
        if (computer === 'all') params.delete('computer');
        else params.set('computer',computer);
        page.query = params.size ? '?' + params : '';
        history.replaceState(history.state, '', '/tasks' + page.query);
        saveTabs();
      },
    });
    for (const link of view.shadow.querySelectorAll('nav a')) {
      const target = link.dataset.label;
      link.href = target === 'finished' ? '/tasks?mode=finished' : '/tasks';
      link.onclick = event => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        const params = new URLSearchParams();
        if (target === 'finished') params.set('mode','finished');
        const computer = taskModes.get(target)?.dashboard.computer() || dashboard.computer();
        if (computer !== 'all') params.set('computer',computer);
        show('tasks', {query:params.size ? '?' + params : ''});
      };
    }
    const result = {view,options,dashboard};
    taskModes.set(mode,result);
    return result;
  }
  function bindTask(page) {
    const params = new URLSearchParams(page.query);
    const mode = params.get('mode') === 'finished' ? 'finished' : 'running';
    const {view,dashboard} = taskView(mode, page.query);
    if (page.catalog !== dashboard) {
      page.catalog?.setActive(false);
      page.catalog = dashboard;
      page.view.replaceChildren(view.host);
      page.reportWarnings = [];
    }
    dashboard.setComputer(params.get('computer') || 'all');
    if (selected === 'tasks') {
      taskMode = mode;
      dashboard.setActive(true);
    }
  }
  function bindSettings() {
    const slot = find('task-settings-slot');
    if (!slot) return;
    const {options,dashboard} = taskView(taskMode);
    if (slot.firstChild !== options.host) slot.replaceChildren(options.host);
    dashboard.display(language());
    settings.render();
    const layout = find('archive-layout');
    layout.onchange = event => {
      preference = event.target.value;
      localStorage.setItem('learndl-model-preview-layout', preference);
      for (const page of pages.values()) page.catalog?.display(language(), preference);
    };
    settings.poll(true);
  }
  function bindMail(page) {
    const params = new URLSearchParams(page.query);
    const managing = !guest && params.get('mode') === 'manage';
    page.view.append(find('archive-mail-template').content.cloneNode(true));
    page.panel.append(page.view);
    const catalog = mountArtifactLibrary(page.view, {
      mail:true, managing, token, prefix:'/api/model/mail/', query:page.query,
      state:page.viewState, language:language(), other:'/preview',
      toggleMailManagement() {
        if (managing) params.delete('mode');
        else params.set('mode','manage');
        show('mail', {query:params.size ? '?' + params : ''});
      },
      related:run => show('preview',{query:'?' + new URLSearchParams({run}), open:true}),
    });
    async function load() {
      await catalog.load();
      try {
        const issues = await api('model/mail/mail-issues');
        if (page.catalog?.load !== load) return;
        const list = document.createElement('ul');
        list.className = 'archive-mail-issues';
        for (const issue of issues) {
          const row = document.createElement('li');
          const note = issue.problem === 'manifest' ? tr('清单异常','Manifest problem')
            : issue.problem === 'metadata' ? tr('邮件元数据异常','Mail metadata problem')
            : tr('登记文件缺失或不可读','Declared file missing or unreadable');
          row.textContent = [issue.subject || issue.batch,note,issue.files.join(', ')].join(' · ');
          if (issue.id) row.append(' ',button(tr('查看邮件','View email'),
            () => show('mail',{query:'?' + new URLSearchParams({file:issue.id})})));
          list.append(row);
        }
        page.view.querySelector('.archive-mail-issues')?.remove();
        if (issues.length && params.has('issues')) page.view.prepend(list);
        page.reportWarnings = issues.length ? [{
          id:'mail-archive-issues', level:'warning',
          title:['邮件档案有读取异常','Mail archive has unreadable entries'],
          fields:issues.slice(0,8).map(issue=>({label:['批次','Batch'],value:issue.batch + ' · ' + issue.files.join(', ')})),
          solutions:[{operation:'open_mail_issue',label:['查看异常批次','View affected batches'],target:{issues:'1'}}],
        }] : [];
        if (selected === 'mail') drawWarnings();
      } catch (error) {
        if (selected === 'mail' && page.catalog?.load === load) {
          page.reportWarnings = [{id:'mail-archive-unavailable',level:'warning',
            title:['邮件档案检查失败','Mail archive check failed'],
            fields:[{label:['错误','Error'],value:error.message}]}];
          drawWarnings();
        }
      }
    }
    page.catalog = {...catalog,load};
    page.lastMailPoll = Date.now();
    load();
  }
  function drawWarnings() {
    const entries = [...(pages.get(selected)?.reportWarnings || [])];
    for (const [key, state] of modelStatus) {
      if (state.error && (selected === key || selected === managementKey)) {
        entries.push({id:'service-'+key, level:'warning', title:titles[key],
          fields:[{label:['服务错误','Service error'], value:state.error}]});
      }
    }
    window.monitorWarnings?.setSpecific(entries, selected);
  }
  function restoreExperiment(page) {
    if (page.start || page.instance || page.connection) return;
    const instance = availableInstances?.find(row => row.url && sourceKey(row) === page.identity);
    if (instance) bindInstance(page, instance);
    else if (page.waitingForInstance !== !availableInstances) {
      page.waitingForInstance = !availableInstances;
      message(page, page.waitingForInstance
        ? tr('正在检查实验实例…', 'Checking for the experiment…')
        : tr('实验实例未运行。', 'The experiment is not running.'));
    }
  }
  async function bindInstance(page, instance) {
    const connection = page.connection = {};
    page.instance = instance;
    message(page, tr('正在连接实验实例…', 'Connecting to the experiment…'));
    try {
      if (!instance?.url) throw Error(tr('实验实例仍在启动。', 'The experiment is still starting.'));
      await monitorNavigation.waitForRoute(instance.url, language());
      if (page.connection !== connection) return;
      // Recheck process identity after waiting for the gateway to register its port.
      const status = await api('status');
      if (page.connection !== connection) return;
      if (!status.instances.some(row => matches(row, instance) && row.url === instance.url)) {
        throw Error(tr('实验实例已经停止或更换。', 'The experiment has stopped or changed.'));
      }
      const frame = frameFor(tabTitle(page) + ' · ' + page.name);
      frame.sandbox = 'allow-scripts allow-same-origin allow-downloads';
      frame.src = monitorNavigation.address(instance.url);
      page.frame = frame;
      page.panel.replaceChildren(frame);
    } catch (error) {
      if (page.connection === connection) message(page, error.message, page.start ? () => launchPage(page) : () => bindInstance(page, instance));
    } finally {
      if (page.connection === connection) page.connection = null;
    }
  }
  async function launchPage(page) {
    if (page.connection) return;
    if (!page.start) return;
    const connection = page.connection = {};
    if (!page.frame) message(page, tr('正在启动实验…', 'Starting the experiment…'));
    try {
      const result = await page.start();
      if (page.connection !== connection) return;
      const instance = result.instance;
      if (!instance?.pid) throw Error(tr('实验实例未就绪。', 'The experiment is not ready.'));
      page.identity = sourceKey(instance);
      const existing = [...pages.values()].find(other => other !== page && other.identity === page.identity);
      if (existing) {
        existing.start ||= page.start;
        if (selected === page.key) show(existing.key);
        closeTab(page);
        if (!matches(existing.instance, instance) || !existing.frame && !existing.connection) bindInstance(existing, instance);
      } else {
        saveTabs();
        if (!page.frame || !matches(page.instance, instance)) await bindInstance(page, instance);
      }
    } catch (error) {
      if (page.connection === connection) message(page, error.message, () => launchPage(page));
    } finally {
      if (page.connection === connection) page.connection = null;
    }
  }
  function launch(kind, source, start, {model = false, name} = {}) {
    const key = kind + ':' + (model ? 'model:' : '') + source;
    const existing = pages.get(key) || [...pages.values()].find(page => page.identity === key);
    const page = existing || createPage(key, {kind, start, name:name || source.split('/').filter(Boolean).at(-1)});
    show(page.key);
    launchPage(page);
  }
  function openInstance(row, {select = true} = {}) {
    const key = sourceKey(row);
    const page = pages.get(key) || [...pages.values()].find(page => page.identity === key)
      || createPage(key, {identity:key, kind:row.kind, name:experimentName(row)});
    if (select) show(page.key);
    else {
      saveTabs();
      drawTabs();
    }
    if (!matches(page.instance, row) || !page.frame && !page.connection) bindInstance(page, row);
  }
  function openModel(key, {select = true} = {}) {
    if (select) show(key, {open:true});
    else {
      if (!pages.has(key)) createPage(key, {
        query:savedModels.get(key)?.query || '',
        viewState:savedModels.get(key)?.viewState || {},
      });
      saveTabs();
      drawTabs();
    }
  }
  function reconnect(old, instance) {
    for (const page of pages.values()) {
      if (page.instance && matches(page.instance, old)) bindInstance(page, instance);
    }
  }
  function restartMessage(instance, error) {
    for (const page of pages.values()) {
      if (!page.instance || !matches(page.instance, instance)) continue;
      page.connection = null;
      const text = error || tr('正在重启实验实例…', 'Restarting the experiment…');
      message(page, text, error && page.start ? () => launchPage(page) : undefined);
    }
  }
  function update(status) {
    if (reloadingConsole) return;
    if (status.console_instance && consoleInstance && status.console_instance !== consoleInstance) {
      reloadingConsole = true;
      saveTabs();
      location.reload();
      return;
    }
    consoleInstance = status.console_instance || consoleInstance;
    availableInstances = status.instances;
    const current = pages.get(selected);
    if (current?.kind) restoreExperiment(current);
    loadManagement();
    settings.update(status);
    settings.poll();
    for (const [key, id] of Object.entries(serviceIds)) {
      const state = status.model_services.find(service => service.id === id);
      if (state && !modelOperations.has(key)) modelStatus.set(key, state);
    }
    for (const page of pages.values()) {
      if (serviceTabs.includes(page.key)) {
        if (!page.panel.hidden || page.catalog) drawModelPage(page);
      } else if (page.instance && !status.instances.some(row => matches(row, page.instance))) {
        const replacement = status.instances.find(row => row.url && sourceKey(row) === page.identity);
        if (replacement && !page.connection) bindInstance(page, replacement);
        else if (page.frame) message(page, tr('实验实例已停止。', 'The experiment has stopped.'),
          page.start ? () => launchPage(page) : undefined);
      }
    }
    if (selected === 'mail' && current?.catalog && !current.view.hidden && Date.now() - (current.lastMailPoll || 0) >= 60000) {
      current.lastMailPoll = Date.now();
      current.catalog.load();
    }
    drawWarnings();
  }
  function labels() {
    find('archive-tabs').setAttribute('aria-label', tr('项目控制台标签', 'Project Console tabs'));
    find('archive-links').replaceChildren(...settings.navigation().filter(settings.visible).map(key => {
      const link = document.createElement('a');
      link.textContent = tr(...titles[key]);
      link.href = '/' + key;
      link.onclick = event => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        show(key, {open:true});
      };
      if (key === 'manage' && guest) {
        link.removeAttribute('href');
        link.setAttribute('aria-disabled', 'true');
        link.onclick = null;
        link.title = tr('仅供本机管理员使用', 'Available to local administrators');
        const permission = document.createElement('small');
        permission.id = 'archive-manage-permission';
        permission.textContent = tr('仅本机', 'Local only');
        link.setAttribute('aria-describedby', permission.id);
        return [link, permission];
      }
      return link;
    }).flat(), settings.otherServices());
    for (const [id, help] of Object.entries(toolbarHelp)) {
      const control = find(id);
      control.removeAttribute('title');
      control.setAttribute('aria-description', tr(...help));
    }
    if (find('settings-display')) {
      find('settings-display').textContent = tr('显示与预览', 'Display and preview');
      find('settings-instances').textContent = tr('实验实例上限', 'Experiment instance limits');
      find('layout-label').textContent = tr('桌面预览布局', 'Desktop preview layout');
      const layout = find('archive-layout');
      layout.options[0].textContent = tr('下方预览', 'Preview below');
      layout.options[1].textContent = tr('右侧预览', 'Preview on the right');
      layout.value = preference || 'below';
    }
    settings.renderMaintenance();
    for (const page of pages.values()) page.catalog?.display(language(), preference);
    if (!pages.has(managementKey)) managementPage.catalog?.display(language());
    for (const {dashboard} of taskModes.values()) dashboard.display(language());
    settings.render();
    drawTabs();
  }
  function init() {
    for (const [id, help] of Object.entries(toolbarHelp)) {
      const control = find(id);
      const reveal = () => showTooltip(control, tr(...help));
      control.addEventListener('pointerenter', event => {
        if (event.pointerType !== 'touch') reveal();
      });
      control.addEventListener('pointerleave', hideTooltip);
      control.addEventListener('focus', () => {
        if (control.matches(':focus-visible')) reveal();
      });
      control.addEventListener('blur', hideTooltip);
    }
    const navigate = () => {
      const {key, query} = route();
      show(guest && key === 'manage' ? managementKey : key, {push:false, query:serviceTabs.includes(key) ? query : undefined});
    };
    addEventListener('popstate', navigate);
    addEventListener('scroll', hideTooltip, true);
    addEventListener('resize', hideTooltip);
    addEventListener('keydown', event => { if (event.key === 'Escape') hideTooltip(); });
    const bindWarnings = () => {
      if (!guest) window.monitorWarnings.registerAction('remote_install', async ({revision, digest}) => {
        try {
          await api('watchdog-authorize', {revision, digest}, false);
        } catch {
          throw Error(tr('未能确认终端已打开。请检查已有的终端窗口，刷新警告后再试。',
            'Could not confirm Terminal opened. Check existing windows and refresh the warning before retrying.'));
        }
      });
      window.monitorWarnings.registerAction('rescan_storage', finishedAt => {
        if (selected === 'storage') return pages.get('storage')?.catalog?.rescanReport(finishedAt);
      });
      window.monitorWarnings.registerAction('open_task_host', ({computer}) =>
        show('tasks',{query:'?' + new URLSearchParams({computer}), open:true}));
      window.monitorWarnings.registerAction('open_mail_issue', ({issues}) =>
        show('mail',{query:'?' + new URLSearchParams({issues}), open:true}));
      if (!guest) window.monitorWarnings.registerAction('restart_dependencies', ({targets}) =>
        settings.restart(targets,true));
      drawWarnings();
    };
    if (window.monitorWarnings) bindWarnings();
    else addEventListener('monitor-warnings-ready', bindWarnings, {once:true});
    find('project-status-toggle').onclick = () => show(managementKey);
    find('settings-toggle').onclick = () => show('settings');
    versions.ontoggle = watchdog.ontoggle = () => loadManagement();
    restoreTabs();
    navigate();
  }
  return {init, labels, launch, openInstance, openModel, operateModel, closeStopped, reconnect, restartMessage, update,
    refreshModel:() => {
      const page = pages.get(selected);
      if (selected === managementKey) return loadManagement(true);
      return page?.view && !page.view.hidden ? page.catalog.load() : undefined;
    }};
}
