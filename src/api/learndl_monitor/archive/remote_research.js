/* Explicit remote research actions using the existing paired transport. */
function mountRemoteResearch(section, {api, language}) {
  let host, plans = [], after, busy = false, last, training, error, result, pendingTraining;
  let pause, preview;
  const title = section.querySelector('h2');
  const content = section.lastElementChild;
  const t = (zh, en) => language === 'en' ? en : zh;
  const node = (tag, text) => {
    const item = document.createElement(tag);
    if (text != null) item.textContent = text;
    return item;
  };
  const button = (text, action) => {
    const item = node('button', text);
    item.type = 'button';
    item.disabled = busy;
    item.onclick = action;
    return item;
  };
  function showReceipt(receipt) {
    if (!receipt) return;
    const value = receipt.result;
    result = value;
    if (value.code === 'research_pause') pause = value;
    if (value.code === 'stop_preview') preview = value.preview_id;
    if (value.code === 'training_catalog') {
      for (const plan of value.plans) if (!plans.some(row => row.plan === plan.plan)) plans.push(plan);
      after = value.next;
    }
    if (pendingTraining === receipt.id && receipt.state === 'rejected') {
      pendingTraining = null;
      remember();
    }
    if (value.code === 'training_registered') {
      training = receipt.id;
      pendingTraining = null;
      remember();
    }
  }
  function remember() {
    if (!host) return;
    try { localStorage.setItem('learndl-research:' + host, JSON.stringify({last, training, pendingTraining})); }
    catch (_) { /* The receiver keeps a durable outbox independent of this display. */ }
  }
  async function action(payload) {
    if (!host || busy) return;
    const target = host;
    busy = true;
    error = '';
    render();
    try {
      const reply = await api('remote-research', {host:target, ...payload});
      if (host !== target) return;
      if (reply.request_id) {
        last = reply.request_id;
        if (payload.operation === 'training.submit') pendingTraining = reply.request_id;
        remember();
      }
      if (!reply.receipt) result = {code:reply.status || 'pending', request_id:last};
      showReceipt(reply.receipt);
    } catch (failure) {
      if (host === target) error = failure.message;
    } finally {
      busy = false;
      render();
    }
  }
  const send = (operation, parameters = {}) => action({operation, parameters});
  function render() {
    title.textContent = t('远程科研','Remote research');
    if (section.hidden || !section.open) return;
    const form = node('div');
    form.append(button(t('读取获准计划','Fetch approved plans'), () => {
      plans = []; after = null; send('training.catalog');
    }));
    if (after) form.append(button(t('下一页','Next page'), () => send('training.catalog', {after})));
    if (plans.length) {
      const select = node('select');
      select.setAttribute('aria-label', t('训练计划','Training plan'));
      for (const plan of plans) select.append(node('option', plan.plan));
      form.append(select, button(t('登记一次训练','Register one training run'), () => {
        if (pendingTraining) return action({request_id:pendingTraining});
        const chosen = plans.find(plan => plan.plan === select.value);
        if (chosen) send('training.submit', chosen);
      }));
    }
    if (last) {
      form.append(button(t('查原回执','Check original receipt'), () => action({request_id:last})));
      if (!result || ['uncertain','pending'].includes(result.code)) {
        form.append(button(t('补投同一请求','Retry original request'), () => action({request_id:last,resend:true})));
      }
    }
    if (training) form.append(button(t('查询训练进度','Check training progress'),
      () => send('training.status', {request_id:training})));
    const controls = node('div');
    const minutes = node('input');
    minutes.type = 'number'; minutes.min = '1'; minutes.max = '240'; minutes.value = '60';
    minutes.setAttribute('aria-label', t('暂停分钟数','Pause duration in minutes'));
    const startPause = mode => {
      const count = Number(minutes.value);
      if (!Number.isInteger(count) || count < 1 || count > 240) return;
      const generation = pause?.active ? {generation:pause.generation} : {};
      send('research.pause', {mode, minutes:count, ...generation});
    };
    controls.append(button(t('查询研究暂停','Check research pause'), () => send('research.status')),
      minutes, button(t('暂停新任务','Pause new work'), () => startPause('new')),
      button(t('安全让出算力','Yield at a checkpoint'), () => startPause('yield')));
    if (pause?.active) {
      controls.append(button(t('提前恢复','Resume research'), () => send('research.resume', {generation:pause.generation})),
        node('p', t('暂停截止 ','Paused until ') + new Date(pause.expires_at * 1000).toLocaleString()));
      const targets = node('ul');
      for (const item of pause.targets) targets.append(node('li', item.run_id + ' · ' + item.stage));
      controls.append(targets);
    }
    form.append(controls);
    const stopper = node('div');
    const run = node('input');
    run.setAttribute('aria-label', t('受管研究 Run ID','Managed research Run ID'));
    run.placeholder = 'Run ID';
    stopper.append(run, button(t('预览远程终止','Preview remote stop'), () => {
      const identity = run.value.trim();
      if (/^[0-9a-f]{32}$/.test(identity)) send('stop.preview', {run_id:identity});
    }));
    if (preview) {
      stopper.append(node('p', t('终止需服务器管理员交互确认。预览 ID ', 'A server administrator must confirm. Preview ID ') + preview),
        button(t('查询终止状态','Check stop status'), () => send('stop.status', {preview_id:preview})));
    }
    form.append(stopper);
    const output = node('p', error || (result ? [result.phase ?? result.code, result.reference,
      result.reason, result.request_id ?? last].filter(Boolean).join(' · ') : ''));
    output.setAttribute('role', 'status');
    content.replaceChildren(form, output);
  }
  section.addEventListener('toggle', render);
  return {target(value) {
    if (value === host) return;
    host = value;
    section.hidden = !host;
    plans = []; after = null; result = null; error = ''; pause = null; preview = null;
    last = null; training = null; pendingTraining = null;
    if (host) {
      try {
        const saved = JSON.parse(localStorage.getItem('learndl-research:' + host));
        last = saved?.last; training = saved?.training; pendingTraining = saved?.pendingTraining;
      } catch (_) { /* A fresh page can still submit requests. */ }
    }
    render();
  }, display(value) { language = value; render(); }};
}
