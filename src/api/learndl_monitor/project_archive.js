/* Project Archive tabs and shared service controls. */
function experimentName(row) {
  const parts = (row.archive_source || row.display_source || row.source || '').split(/[\\/]/).filter(Boolean);
  const build = parts.findIndex(part => /^build\d{8}\./.test(part));
  const results = parts.lastIndexOf('results');
  const model = parts.findLast(part => /^(?:st@)?(?:nn|boost|factor|linear)@/.test(part));
  const name = (build > 0 && parts[build - 1])
    || (results > 0 && parts.includes('models') && parts[results - 1]) || model || parts.at(-1);
  return name?.replace(/\.(?:zip|sqlite3?|db)$/i, '') || row.kind + ' · ' + row.pid;
}

function createProjectArchive({api, language, token, mailOrigin}) {
  const find = id => document.getElementById(id);
  const guest = document.documentElement.dataset.monitorRole === 'guest';
  const tr = (zh, en) => language() === 'zh' ? zh : en;
  const titles = {
    preview: ['模型预览', 'Model Preview'],
    manage: ['模型管理', 'Model Management'],
    storage: ['存储洞察', 'Storage Insights'],
    instances: ['实例管理', 'Instances'],
  };
  const serviceTabs = ['preview', 'manage', 'storage'];
  const pages = new Map();
  let selected = 'instances';
  const modelStatus = new Map(), modelOperations = new Map(), savedModels = new Map();
  const serviceIds = {preview:'model_preview', manage:'model_management', storage:'storage'};
  const recent = ['instances'];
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
  let instancesScroll = 0;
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
  const route = () => ({
    key: history.state?.archiveTab || (serviceTabs.includes(location.pathname.slice(1)) ? location.pathname.slice(1) : 'instances'),
    query: location.search,
  });
  function createPage(key, options = {}) {
    const panel = document.createElement('section');
    const page = {key, panel, ...options};
    panel.hidden = true;
    panel.setAttribute('role', 'tabpanel');
    find('archive-pages').append(panel);
    pages.set(key, page);
    return page;
  }
  function show(key, {query, push = true} = {}) {
    if (guest && key === 'manage') return;
    const model = serviceTabs.includes(key);
    let page = pages.get(key);
    if (model && !page) page = createPage(key, {
      query:savedModels.get(key)?.query || '',
      viewState:savedModels.get(key)?.viewState || {},
    });
    if (!page && key !== 'instances') key = 'instances';
    const previous = pages.get(selected);
    const switched = selected !== key;
    const changedQuery = model && query !== undefined && page.query !== query;
    if (switched || changedQuery) {
      if (previous?.view && !previous.view.hidden) previous.catalog?.save?.();
      if (previous) previous.scroll = scrollY;
      if (selected === 'instances') instancesScroll = scrollY;
    }
    if (changedQuery) {
      page.query = query;
      page.viewState = {...page.viewState, active:'', activeModel:'', activeBuild:null, scroll:0};
      page.scroll = 0;
      page.catalog?.dispose();
      page.catalog = null;
      page.view?.remove();
      page.view = null;
    }
    if (push && (switched || changedQuery)) {
      history.pushState({archiveTab:key}, '', model ? '/' + key + page.query : '/instances');
    }
    selected = key;
    if (recent.includes(key)) recent.splice(recent.indexOf(key), 1);
    recent.push(key);
    find('archive-instances').hidden = key !== 'instances';
    for (const item of pages.values()) item.panel.hidden = item.key !== key;
    drawTabs();
    if (model) {
      drawModelPage(page);
      const state = modelStatus.get(key);
      if (!state || state.state === 'stopped') operateModel(key, 'start');
    }
    if (switched || changedQuery) scrollTo(0, key === 'instances' ? instancesScroll : page?.scroll || page?.viewState?.scroll || 0);
    drawWarnings();
  }
  function drawTabs() {
    const bar = find('archive-tabs');
    const focused = document.activeElement?.dataset.archiveTab;
    const scroll = bar.scrollLeft;
    hideTooltip();
    titleObserver.disconnect();
    bar.replaceChildren();
    for (const page of [{key:'instances'}, ...pages.values()]) {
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
      if (page.key !== 'instances') {
        const close = button('×', () => closeTab(page));
        close.className = 'close-tab';
        close.setAttribute('aria-label', tr('关闭标签 ', 'Close tab ') + (tab.getAttribute('aria-label') || tab.textContent));
        group.append(close);
      }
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
  function closeTab(page) {
    if (serviceTabs.includes(page.key)) {
      if (page.key === selected && page.view && !page.view.hidden) page.catalog?.save?.();
      savedModels.set(page.key, {query:page.query, viewState:page.viewState});
      page.catalog?.dispose();
    }
    page.connection = null;
    pages.delete(page.key);
    const recentIndex = recent.indexOf(page.key);
    if (recentIndex !== -1) recent.splice(recentIndex, 1);
    page.panel.remove();
    if (selected === page.key) show(recent.at(-1) || 'instances');
    else drawTabs();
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
    const ready = ['running','scanning'].includes(state.state) && Boolean(state.url);
    if (page.key === 'storage' && page.catalog && (!ready || page.worker !== state.url)) {
      page.catalog.dispose();
      page.view.remove();
      page.catalog = page.view = null;
      page.reportWarnings = [];
    }
    page.status.hidden = ready;
    if (page.view) page.view.hidden = !ready;
    if (!ready) {
      page.status.textContent = [stateLabel(state.state), state.error].filter(Boolean).join(' · ');
      if (!state.pid && (state.state === 'stopped' || state.error)) {
        page.status.append(button(tr('启动', 'Start'), () => operateModel(page.key, 'start')));
      }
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
      page.view.append(find(page.key === 'manage' ? 'model-management-template' : 'model-preview-template').content.cloneNode(true));
      const management = page.view.querySelector('#management');
      if (management) management.hidden = false;
      page.panel.append(page.view);
      page.catalog = mountArtifactLibrary(page.view, {native:true, managing:page.key === 'manage',
        prefix:'/api/model/' + page.key + '/', token, other:mailOrigin, query:page.query,
        state:page.viewState, layout:preference, language:language(),
        goTo:query => show('preview', {query}),
        openExperiment:(kind, id, name) => launch(kind, id, () => api('action', {action:'start_model', kind, id}), {model:true, name}),
      });
      const scroll = page.scroll || page.viewState.scroll || 0;
      page.catalog.load().then(() => {
        if (scroll && pages.get(selected) === page) scrollTo(0, scroll);
      });
    }
  }
  function drawWarnings() {
    const entries = [...(pages.get(selected)?.reportWarnings || [])];
    for (const [key, state] of modelStatus) {
      if (state.error && (selected === key || selected === 'instances')) {
        entries.push({id:'service-'+key, level:'warning', title:titles[key],
          fields:[{label:['服务错误','Service error'], value:state.error}]});
      }
    }
    window.monitorWarnings?.setSpecific(entries, selected);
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
      } else if (!page.frame || !matches(page.instance, instance)) await bindInstance(page, instance);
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
    else drawTabs();
    if (!matches(page.instance, row) || !page.frame && !page.connection) bindInstance(page, row);
  }
  function openModel(key, {select = true} = {}) {
    if (select) show(key);
    else {
      if (!pages.has(key)) createPage(key, {
        query:savedModels.get(key)?.query || '',
        viewState:savedModels.get(key)?.viewState || {},
      });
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
    for (const [key, id] of Object.entries(serviceIds)) {
      const state = status.model_services.find(service => service.id === id);
      if (state && !modelOperations.has(key)) modelStatus.set(key, state);
    }
    for (const page of pages.values()) {
      if (serviceTabs.includes(page.key)) {
        if (!page.panel.hidden || page.catalog) drawModelPage(page);
      } else if (page.frame && page.instance && !status.instances.some(row => matches(row, page.instance))) {
        message(page, tr('实验实例已停止。', 'The experiment has stopped.'), page.start ? () => launchPage(page) : undefined);
      }
    }
    drawWarnings();
  }
  function labels() {
    find('archive-tabs').setAttribute('aria-label', tr('项目档案标签', 'Project Archive tabs'));
    find('archive-links').replaceChildren(...serviceTabs.map(key => {
      const link = document.createElement('a');
      link.textContent = tr(...titles[key]);
      link.href = '/' + key;
      link.onclick = event => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        show(key);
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
    }).flat());
    find('settings-display').textContent = tr('显示', 'Display');
    find('settings-instances').textContent = tr('实验实例', 'Experiment instances');
    find('settings-service').textContent = tr('服务', 'Service');
    find('layout-label').textContent = tr('桌面预览布局', 'Desktop preview layout');
    const layout = find('archive-layout');
    layout.options[0].textContent = tr('下方预览', 'Preview below');
    layout.options[1].textContent = tr('右侧预览', 'Preview on the right');
    layout.value = preference || 'below';
    for (const page of pages.values()) page.catalog?.display(language(), preference);
    drawTabs();
  }
  function init() {
    const navigate = () => {
      const {key, query} = route();
      show(guest && key === 'manage' ? 'instances' : key, {push:false, query:serviceTabs.includes(key) ? query : undefined});
    };
    addEventListener('popstate', navigate);
    addEventListener('scroll', hideTooltip, true);
    addEventListener('resize', hideTooltip);
    addEventListener('monitor-warnings-ready', () => {
      window.monitorWarnings.registerAction('rescan_storage', finishedAt => {
        if (selected === 'storage') return pages.get('storage')?.catalog?.rescanReport(finishedAt);
      });
      drawWarnings();
    });
    find('archive-layout').onchange = event => {
      preference = event.target.value;
      localStorage.setItem('learndl-model-preview-layout', preference);
      for (const page of pages.values()) page.catalog?.display(language(), preference);
    };
    navigate();
  }
  return {init, labels, launch, openInstance, openModel, operateModel, reconnect, restartMessage, update,
    refreshModel:() => {
      const page = pages.get(selected);
      return page?.view && !page.view.hidden ? page.catalog.load() : undefined;
    }};
}
