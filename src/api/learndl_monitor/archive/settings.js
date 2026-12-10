/* Project Console preferences, service maintenance, and shared restart results. */
function createArchiveSettings({api, tr, serviceIds, titles, guest, preferences, changed, onResearch, openResearch}) {
  const find = id => document.getElementById(id);
  const caption = key => tr(...titles[key]);
  const titleFor = id => {
    const key = Object.keys(serviceIds).find(key => serviceIds[key] === id);
    if (key) return caption(key);
    return ({experiments:tr('项目控制台','Project Console'), research:tr('研究工作台','Research Workbench')})[id] || id;
  };
  let snapshot, archiveStatus, pending = false, reloading = false;
  let lastPoll = 0;
  const dismissalKey = 'learndl-dismissed-restart-batch';
  let dismissedBatch = localStorage.getItem(dismissalKey);
  let displayedBatch = false;
  const element = (tag, text) => {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  };
  const control = (text, handler, disabled = false) => {
    const node = element('button', text);
    node.type = 'button';
    node.disabled = disabled;
    node.onclick = handler;
    return node;
  };
  function navigation() {
    const ids = [...preferences.order];
    for (const id of Object.values(serviceIds)) if (!ids.includes(id)) ids.push(id);
    return ids.map(id => Object.keys(serviceIds).find(key => serviceIds[key] === id)).filter(Boolean);
  }
  const visible = key => !preferences.hidden.includes(serviceIds[key]);
  function showError(error) {
    const status = find('archive-batch');
    displayedBatch = false;
    status.hidden = false;
    status.textContent = error.message;
  }
  async function change(body) {
    try {
      const response = await api('control/preferences', body);
      preferences = response.preferences;
      changed();
    } catch (error) { showError(error); render(); }
  }
  function renderDesktopUpgrade() {
    const section = find('desktop-upgrade-settings');
    if (!section) return;
    const progress = snapshot?.desktop_upgrade;
    section.hidden = guest || !progress?.available;
    if (section.hidden) return;
    find('desktop-upgrade-heading').textContent = tr('本机升级','Local upgrade');
    find('desktop-upgrade-label').textContent = tr('启用本机自动升级','Enable local automatic upgrades');
    find('desktop-upgrade-description').textContent = tr(
      '工作区持续干净 30 秒后，每 10 分钟检查一次上游。只快进更新，补丁通过验证后才自动重启受影响的服务。',
      'Checks upstream every 10 minutes after the workspace stays clean for 30 seconds. Updates only fast-forward, and affected services restart after patch verification.');
    const toggle = find('desktop-upgrade-enabled');
    if (!toggle.disabled) toggle.checked = preferences.desktop_auto_upgrade === true;
    toggle.onchange = async () => {
      toggle.disabled = true;
      try {
        await change({desktop_auto_upgrade:toggle.checked});
      } finally {
        toggle.disabled = false;
        renderDesktopUpgrade();
      }
    };
    const status = find('desktop-upgrade-status');
    const messages = {
      checkout: tr('正在验证新代码','Verifying the checkout'),
      waiting: tr('等待补丁或维护','Waiting for patches or maintenance'),
      blocked: tr('需要手动处理','Manual attention required'),
      deferred: tr('升级暂缓','Upgrade deferred'),
      error: tr('升级检查失败','Upgrade check failed'),
    };
    const parts = [messages[progress.phase], progress.reason];
    if (progress.patch_log) parts.push(tr('补丁日志','Patch log') + ' ' + progress.patch_log);
    if (progress.checked_at) parts.push(tr('上次检查','Last checked') + ' ' +
      new Date(progress.checked_at * 1000).toLocaleString());
    status.textContent = parts.filter(Boolean).join(' · ');
    status.hidden = !preferences.desktop_auto_upgrade || !status.textContent;
  }
  function render() {
    const panel = find('navigation-preferences');
    if (!panel) return;
    renderDesktopUpgrade();
    for (const [id, name] of Object.entries({
      'settings-navigation':tr('导航与排序','Navigation and order'),
      'settings-tasks':tr('任务中心','Task Center'),
      'mail-attachment-label':tr('邮件附件','Mail attachments'),
    })) find(id).textContent = name;
    const attachment = find('mail-attachment-mode');
    attachment.options[0].textContent = tr('浏览器预览','Preview in browser');
    attachment.options[1].textContent = tr('在电脑上打开','Open on host');
    attachment.value = !guest && localStorage.getItem('learndl-mail-attachment-mode') === 'open' ? 'open' : 'preview';
    attachment.disabled = guest;
    attachment.onchange = () => localStorage.setItem('learndl-mail-attachment-mode', attachment.value);
    if (guest) {
      panel.replaceChildren(element('p', tr('共享导航仅本机管理员可调整。','Local administrators can change shared navigation.')));
      return;
    }
    const order = navigation();
    const shown = order.filter(visible);
    const rows = order.map(key => {
      const row = element('div'), label = element('label'), check = element('input');
      row.className = 'preference-item';
      check.type = 'checkbox';
      check.checked = visible(key);
      check.onchange = () => change({service:serviceIds[key], visible:check.checked});
      label.append(check, ' ' + caption(key));
      const index = shown.indexOf(key);
      row.append(label,
        control(tr('上移','Move up'), () => change({service:serviceIds[key], move:'earlier'}), index < 1),
        control(tr('下移','Move down'), () => change({service:serviceIds[key], move:'later'}), index < 0 || index === shown.length - 1));
      return row;
    });
    panel.replaceChildren(...rows, control(tr('全部显示','Show all'), () => change({show_all:true})));
  }
  function renderMaintenance() {
    const panel = find('archive-maintenance');
    if (!panel) return;
    find('archive-versions-heading').textContent = tr('版本与补丁','Versions and patches');
    find('archive-maintenance-heading').textContent = tr('服务维护','Service maintenance');
    find('archive-logs-heading').textContent = tr('运行日志','Runtime logs');
    const notice = find('archive-project-permission');
    notice.hidden = !guest;
    panel.hidden = guest;
    find('archive-project-logs').hidden = guest;
    if (guest) {
      notice.textContent = tr('全局维护操作与运行日志仅供本机管理员使用。','Global maintenance actions and runtime logs are available to local administrators.');
      return;
    }
    const maintenance = (label, description, handler) => {
      const row = element('div');
      row.className = 'archive-maintenance-action';
      const detail = element('p', description);
      detail.id = 'maintenance-description-' + rowCount++;
      const button = control(label, handler, pending || Boolean(snapshot?.restart_batch?.active));
      button.setAttribute('aria-describedby', detail.id);
      row.append(button, detail);
      return row;
    };
    let rowCount = 0;
    panel.replaceChildren(
      maintenance(tr('重启档案网页服务','Restart archive web service'),
        tr('重新载入档案页面，已运行的子服务和实验继续运行。','Reload the archive web service while keeping its child services and experiments running.'), async () => {
        try {
          const {services} = await api('control/services');
          const shell = services.find(row => row.id === 'experiments');
          if (shell?.pid) await restart([shell],false,false,tr('重启档案网页服务？','Restart the archive web service?'));
        } catch (error) { showError(error); }
      }),
      maintenance(tr('重启后台控制器','Restart controller'),
        tr('重新载入负责服务启动、恢复和批量操作的后台控制进程。','Reload the controller that starts and recovers services and runs batch operations.'), async () => {
        if (!confirm(tr('重启后台控制器？','Restart the controller?'))) return;
        try {
          await api('control/restart', {});
          await new Promise(resolve => setTimeout(resolve, 800));
          await poll(true);
        } catch (error) { showError(error); }
      }),
      maintenance(tr('重启所有运行中的服务','Restart all running services'),
        tr('逐项重启正在运行的服务和受管实验，显示每项结果。','Restart running services and managed experiments, and show each result.'), async () => {
        try {
          const data = await api('control/services');
          const targets = data.services.filter(row => row.state === 'running').map(({id,pid,created}) => ({id,pid,created}));
          targets.push(...(archiveStatus?.instances || []).filter(row => row.status === 'running' && row.origin === 'managed' && row.source)
            .map(({kind,pid,created}) => ({kind,pid,created})));
          await restart(targets);
        } catch (error) { showError(error); }
      }),
      maintenance(tr('停止项目控制台','Stop Project Console'),
        tr('停止档案网页、受管子服务和实验实例。可在停止页重新启动档案。','Stop the archive web service, its managed services, and experiments. Reopen the archive from the exit page.'), async () => {
        if (!confirm(tr('停止项目控制台及其受管服务？','Stop Project Console and its managed services?'))) return;
        try {
          const {services} = await api('control/services');
          const row = services.find(item => item.id === 'experiments');
          try {
            await api('control/action', {service:'experiments', action:'exit', pid:row?.pid, created:row?.created});
          } catch (error) {
            // The archive can stop while forwarding the controller's response.
            if (!(error instanceof TypeError)) throw error;
          }
          const bridge = document.querySelector('.service-restart');
          const destination = new URL('/stopped', location.href);
          if (bridge?.dataset.consolePort) destination.port = bridge.dataset.consolePort;
          destination.searchParams.set('lang', tr('zh','en'));
          location.replace(destination.href);
        } catch (error) { showError(error); }
      }),
    );
    const logs = find('archive-service-logs');
    const waiting = find('archive-logs-waiting');
    waiting.hidden = Boolean(snapshot?.services.length);
    if (!waiting.hidden) {
      waiting.textContent = snapshot ? tr('暂无可读取的日志。','No logs are available.')
        : tr('正在等待后台控制器…','Waiting for the controller…');
    }
    if (!logs.children.length && snapshot?.services.length) {
      const select = element('select'), contents = element('pre');
      contents.hidden = true;
      select.setAttribute('aria-label', tr('日志来源','Log source'));
      for (const service of snapshot.services) select.append(new Option(titleFor(service.id), service.id));
      select.onchange = () => { contents.hidden = true; };
      const load = control(tr('读取日志','Read log'), async () => {
        select.disabled = load.disabled = true;
        contents.hidden = false;
        contents.textContent = tr('正在读取…','Reading…');
        try { contents.textContent = (await api('control/log?service='+select.value)).log || tr('日志为空。','The log is empty.'); }
        catch (error) { contents.textContent = error.message; }
        finally { select.disabled = load.disabled = false; }
      });
      const actions = element('div');
      actions.className = 'row';
      actions.append(select, load);
      logs.append(actions, contents);
    } else if (logs.children.length) {
      const select = logs.querySelector('select');
      select.setAttribute('aria-label', tr('日志来源','Log source'));
      for (const option of select.options) option.textContent = titleFor(option.value);
      logs.querySelector('button').textContent = tr('读取日志','Read log');
    }
  }
  function targetName(row) {
    return row.name ? tr(...row.name) : row.id ? titleFor(row.id) :
      (row.kind === 'tensorboard' ? 'TensorBoard' : 'Optuna');
  }
  function drawBatch(batch) {
    const status = find('archive-batch');
    const batchKey = batch?.id ?? JSON.stringify(batch);
    if (!batch || (!batch.active && (batchKey === dismissedBatch ||
        JSON.stringify(batch) === sessionStorage.getItem('learndl-dismissed-restarts')))) {
      if (displayedBatch) {
        status.hidden = true;
        status.replaceChildren();
        displayedBatch = false;
      }
      return;
    }
    const list = element('ul');
    const states = {
      pending:tr('等待','Pending'), restarting:tr('重启中','Restarting'),
      restarted:tr('已重启','Restarted'), failed:tr('失败','Failed'), skipped:tr('已跳过','Skipped'),
    };
    const targets = Object.values(batch.services);
    for (const row of targets) list.append(element('li',
      [targetName(row), 'PID ' + row.pid, states[row.state], row.error].filter(Boolean).join(' · ')));
    status.hidden = false;
    displayedBatch = true;
    status.replaceChildren(element('strong', batch.active ? tr('正在重启服务','Restarting services') :
      tr('服务重启结果','Service restart results')), list);
    const failed = targets.filter(row => row.state === 'failed');
    if (!batch.active && failed.length) status.append(control(tr('重试失败项','Retry failed services'), async () => {
      try {
        await restart(failed, batch.affected, true);
      } catch (error) { showError(error); }
    }));
    if (!batch.active) status.append(control(tr('关闭结果','Dismiss results'), () => {
      dismissedBatch = batchKey;
      localStorage.setItem(dismissalKey, batchKey);
      drawBatch(batch);
    }));
  }
  async function restart(targets, affected = false, retry = false, label = null) {
    if (!targets.length || pending) return;
    const title = retry ? tr('重试失败项？','Retry failed services?') :
      affected ? tr('重启受影响服务？','Restart affected services?') : tr('重启全部运行服务？','Restart all running services?');
    if (!confirm([label || title, ...targets.map(row => targetName(row) + ' · PID ' + row.pid)].join('\n'))) return;
    const clean = targets.map(({id,kind,pid,created}) => ({id,kind,pid,created}));
    pending = true;
    try {
      const result = await api('control/restart-services', {targets:clean, affected, retry});
      drawBatch(result.restart_batch);
    } finally {
      pending = false;
    }
  }
  async function poll(force = false) {
    if (guest || reloading || (!force && Date.now() - lastPoll < 4000 && !snapshot?.restart_batch?.active)) return;
    reloading = true;
    lastPoll = Date.now();
    try {
      const data = await api('control/services');
      const firstResponse = !snapshot;
      const previous = snapshot?.restart_batch;
      snapshot = data;
      onResearch(data.services.find(row => row.id === 'research'));
      const batch = data.restart_batch;
      if (JSON.stringify(batch) !== JSON.stringify(previous)) {
        drawBatch(batch);
        renderMaintenance();
      } else if (firstResponse) renderMaintenance();
      renderDesktopUpgrade();
      if (JSON.stringify(data.preferences) !== JSON.stringify(preferences)) {
        preferences = data.preferences;
        changed();
      }
    } catch { /* Keep the most recent state during controller restart. */ }
    finally { reloading = false; }
  }
  function otherServices() {
    const menu = element('details'), label = element('summary', tr('其他服务','Other services'));
    const links = element('div');
    menu.className = 'archive-other monitor-menu';
    links.className = 'monitor-panel';
    const research = element('a', titleFor('research')), sync = element('a', 'Syncthing');
    if (guest) {
      for (const link of [research, sync]) {
        link.setAttribute('aria-disabled','true');
        link.title = tr('仅供本机管理员使用','Available to local administrators');
      }
      links.append(research,sync,element('small',tr('仅本机','Local only')));
    } else {
      sync.href = 'http://127.0.0.1:8384/';
      sync.target = '_blank'; sync.rel = 'noopener noreferrer';
      research.href = '#research';
      research.onclick = event => {
        event.preventDefault();
        menu.open = false;
        openResearch();
      };
      links.append(research,sync);
    }
    menu.append(label,links);
    return menu;
  }
  function update(status) {
    archiveStatus = status;
  }
  addEventListener('storage', event => {
    if (event.key !== dismissalKey) return;
    dismissedBatch = event.newValue;
    drawBatch(snapshot?.restart_batch);
  });
  return {navigation, visible, render, renderMaintenance, otherServices, restart, poll, update};
}
