/* Explicit remote research actions using the existing paired transport. */
function mountRemoteResearch(section, {api, language}) {
  let host, plans = [], after, busy = false, last, training, error, result, pendingTraining;
  let retryChannels;
  let pause, preview, reportRequest, localReport, modelDeliveries = [];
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
    if (value.code === 'report_registered') {
      reportRequest = value.request_id;
      remember();
    }
    if (value.code === 'training_catalog') {
      for (const plan of value.plans) if (!plans.some(row => row.plan === plan.plan)) plans.push(plan);
      after = value.next;
    }
    if (pendingTraining === receipt.id && ['succeeded','rejected','unavailable'].includes(receipt.state)) {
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
    try { localStorage.setItem('learndl-research:' + host, JSON.stringify({last, training, pendingTraining, reportRequest})); }
    catch (_) { /* The receiver keeps a durable outbox independent of this display. */ }
  }
  async function action(payload) {
    if (!host || busy) return;
    const target = host;
    busy = true;
    error = '';
    render();
    try {
      if (payload.request_id) {
        last = payload.request_id;
        remember();
      }
      const reply = await api('remote-research', {host:target, ...payload});
      if (host !== target) return;
      if (reply.request_id) {
        last = reply.request_id;
        if (payload.operation === 'training.submit') pendingTraining = reply.status === 'denied' ? null : reply.request_id;
        if (['denied','expired'].includes(reply.status) && reply.request_id === pendingTraining) pendingTraining = null;
        remember();
      }
      if (!reply.receipt) result = {code:reply.status || 'pending', request_id:last,
        reason:reply.reason === 'syncthing_unavailable' ?
          t('同步目录不可用，请查询原单或通过 SSH 补投。','Syncthing unavailable. Check the original request or retry over SSH.') : reply.reason};
      if (reply.request_id && ['analysis.ic','diagnostic.collect'].includes(payload.operation)) {
        reportRequest = reply.request_id;
        remember();
      }
      localReport = reply.local_report;
      modelDeliveries = reply.training_deliveries || [];
      retryChannels = reply.retry_channels;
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
      if ((!result || ['uncertain','pending'].includes(result.code)) && retryChannels?.length !== 0) {
        form.append(button(t('补投同一请求','Retry original request'), () => action({request_id:last,resend:true})));
        for (const channel of retryChannels || []) {
          form.append(button(channel === 'ssh' ? t('通过 SSH 补投','Retry over SSH') :
            t('通过 Syncthing 补投','Retry over Syncthing'), () => action({request_id:last,resend:true,channel})));
        }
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
    const forRun = operation => {
      const identity = run.value.trim();
      if (/^[0-9a-f]{32}$/.test(identity)) send(operation, {run_id:identity});
    };
    stopper.append(run, button(t('预览远程终止','Preview remote stop'), () => forRun('stop.preview')),
      button(t('申请诊断','Request diagnosis'), () => forRun('diagnostic.collect')));
    if (preview) {
      stopper.append(node('p', t('终止需服务器管理员交互确认。预览 ID ', 'A server administrator must confirm. Preview ID ') + preview),
        button(t('查询终止状态','Check stop status'), () => send('stop.status', {preview_id:preview})));
    }
    form.append(stopper);
    const analysis = node('div');
    const builds = ['A','B'].map(side => {
      const line = node('div');
      const fields = [['model','模型','Model'],['build','构建','Build'],['fingerprint','指纹','Fingerprint']].map(([key,zh,en]) => {
        const input = node('input');
        input.placeholder = side + ' ' + t(zh,en);
        input.setAttribute('aria-label', input.placeholder);
        line.append(input);
        return [key,input];
      });
      analysis.append(line);
      return () => Object.fromEntries(fields.map(([key,input]) => [key,input.value.trim()]));
    });
    const dates = [['start','开始交易日','Start date'],['end','结束交易日','End date']].map(([key,zh,en]) => {
      const input = node('input');
      input.inputMode = 'numeric';
      input.placeholder = t(zh,en) + ' YYYYMMDD';
      input.setAttribute('aria-label', t(zh,en));
      analysis.append(input);
      return [key,input];
    });
    analysis.append(button(t('比较共同交易日 IC','Compare IC on common dates'), () => {
      const [left,right] = builds.map(build => build());
      const entered = dates.filter(([,input]) => input.value.trim());
      if (entered.some(([,input]) => !/^[0-9]{8}$/.test(input.value.trim()))) {
        error = t('日期请使用 YYYYMMDD。','Use YYYYMMDD for dates.');
        render();
        return;
      }
      if (left.model && right.model) send('analysis.ic', {left,right,
        ...Object.fromEntries(entered.map(([key,input]) => [key,Number(input.value)]))});
    }));
    if (reportRequest) analysis.append(button(t('查询报告与接收状态','Check report and receipt'),
      () => send('report.status', {request_id:reportRequest})));
    form.append(analysis);
    if (localReport) form.append(node('pre', JSON.stringify(localReport, null, 2)));
    else if (result?.phase === 'published') {
      form.append(node('p', t('服务器已发布，等待本机接收。','Published by the server. Awaiting local receipt.')));
    }
    for (const item of modelDeliveries) form.append(node('p', item.build + ' · ' +
      (item.mac_received ? t('本机已接收','Received locally') : t('已发布，等待本机接收','Published; awaiting local receipt'))));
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
    plans = []; after = null; result = null; error = ''; pause = null; preview = null; localReport = null; modelDeliveries = [];
    retryChannels = undefined;
    last = null; training = null; pendingTraining = null; reportRequest = null;
    if (host) {
      try {
        const saved = JSON.parse(localStorage.getItem('learndl-research:' + host));
        last = saved?.last; training = saved?.training; pendingTraining = saved?.pendingTraining; reportRequest = saved?.reportRequest;
      } catch (_) { /* A fresh page can still submit requests. */ }
    }
    render();
  }, display(value) { language = value; render(); }};
}
