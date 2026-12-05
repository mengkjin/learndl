/* Watchdog admission controls for the local server administrator. */
function mountArchiveWatchdogPause(root, {api, language}) {
  let lang = language, state, loading = false, saving = false, sampled = -Infinity, mutation = 0;
  let operation, target;
  const scopes = ['business','system'];
  const tr = (zh, en) => lang === 'en' ? en : zh;
  const names = {
    business:['业务任务','Business tasks'], system:['系统更新','System updates'], all:['两类都暂停','Pause both'],
  };
  const effects = {
    business:['暂缓数据更新、自动训练和新一轮备份。持续维护在安全断点退出，其余已开始的业务继续当前一轮。',
      'Data updates, automatic training and new backup rounds wait. Continuous maintenance yields at a checkpoint. Other running business jobs finish their current round.'],
    system:['暂缓自动 Git 更新、自动版本补丁和 Autofix。',
      'Automatic Git updates, version patches and Autofix wait.'],
  };
  const element = (tag, className) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    return node;
  };
  const control = handler => {
    const button = element('button');
    button.type = 'button';
    button.onclick = handler;
    return button;
  };
  const date = timestamp => new Date(timestamp * 1000).toLocaleString(lang);
  const heading = element('h3'), notice = element('p'), status = element('div','pause-scopes');
  notice.setAttribute('role','status');
  const rows = Object.fromEntries(scopes.map(scope => {
    const item = element('div'), label = element('strong'), deadline = element('p');
    const resume = control(() => open('resume', scope));
    item.append(label, deadline, resume);
    status.append(item);
    return [scope, {label, deadline, resume}];
  }));
  const actions = element('div','row pause-actions');
  const pauseButtons = Object.fromEntries([...scopes,'all'].map(scope => {
    const button = control(() => open('pause', scope));
    actions.append(button);
    return [scope, button];
  }));
  const dialog = element('dialog','monitor-upgrade-dialog watchdog-pause-dialog');
  const dialogTitle = element('h2'), form = element('form'), detail = element('p'), preview = element('p');
  dialogTitle.id = 'watchdog-pause-title';
  dialog.setAttribute('aria-labelledby',dialogTitle.id);
  const duration = element('label','monitor-field'), durationLabel = element('span'), preset = element('select');
  preset.append(new Option('', '10'), new Option('', '60'), new Option('', 'custom'));
  duration.append(durationLabel, preset);
  const custom = element('label','monitor-field'), customLabel = element('span'), minutes = element('input');
  minutes.type = 'number';
  minutes.min = '1';
  minutes.step = '1';
  custom.append(customLabel, minutes);
  const failure = element('p'), footer = element('div','row'), cancel = control(() => dialog.close());
  failure.setAttribute('role','alert');
  const submit = element('button');
  submit.type = 'submit';
  submit.value = 'confirm';
  footer.append(cancel, submit);
  form.append(detail, duration, custom, preview, failure, footer);
  dialog.append(dialogTitle, form);
  root.classList.add('archive-watchdog-pause');
  root.append(heading, status, actions, notice, dialog);
  root.hidden = true;

  function runningDeadline(scope) {
    const value = state?.[scope]?.expires_at;
    return value > Date.now() / 1000 ? value : null;
  }
  function scopeStatus(scope) {
    const deadline = runningDeadline(scope);
    return deadline ? tr('暂停至','Paused until') + ' ' + date(deadline) : tr('未暂停','No pause active');
  }
  function actionTitle(scope) {
    if (scope === 'all') return tr(...names.all);
    return tr('暂停' + names[scope][0], 'Pause ' + names[scope][1].toLowerCase());
  }
  function updatePreview() {
    const selected = target === 'all' ? scopes : [target];
    const isPause = operation === 'pause';
    const amount = preset.value === 'custom' ? minutes.valueAsNumber : Number(preset.value);
    minutes.disabled = !isPause || preset.value !== 'custom' || saving;
    minutes.required = !minutes.disabled;
    custom.hidden = !isPause || preset.value !== 'custom';
    const requested = Date.now() / 1000 + amount * 60;
    preview.textContent = selected.map(scope => {
      const current = scopeStatus(scope);
      if (!isPause || !Number.isInteger(amount) || amount < 1 || amount > state.max_minutes) return tr(...names[scope]) + ' · ' + current;
      const next = target === 'all' ? Math.max(requested, runningDeadline(scope) ?? 0) : requested;
      return tr(...names[scope]) + ' · ' + current + ' → ' + tr('预计暂停至','Estimated deadline') + ' ' + date(next);
    }).join('\n');
  }
  function renderDialog() {
    if (!dialog.open) return;
    const isPause = operation === 'pause';
    dialogTitle.textContent = isPause ? actionTitle(target) : tr('恢复' + names[target][0], 'Resume ' + names[target][1].toLowerCase());
    const keepLater = tr('已有较晚截止时间会保留。','Each later existing deadline is kept.');
    const resumeBusiness = tr('恢复后，符合条件的定时任务按原队列补跑。','Eligible scheduled tasks resume through their existing queue.');
    detail.textContent = isPause ? (target === 'all' ? [tr(...effects.business),tr(...effects.system),keepLater].join(' ') : tr(...effects[target]))
      : target === 'business' ? resumeBusiness : tr('自动系统更新将按原有条件重新获得准入。','Automatic system updates can be admitted again under their normal conditions.');
    duration.hidden = !isPause;
    durationLabel.textContent = tr('暂停时长','Pause duration');
    preset.options[0].textContent = tr('10 分钟','10 minutes');
    preset.options[1].textContent = tr('60 分钟','60 minutes');
    preset.options[2].textContent = tr('自定义','Custom');
    preset.disabled = saving;
    customLabel.textContent = tr('分钟','Minutes');
    minutes.max = String(state?.max_minutes ?? 240);
    cancel.textContent = tr('取消','Cancel');
    submit.textContent = isPause ? tr('确认暂停','Confirm pause') : tr('确认恢复','Confirm resume');
    cancel.disabled = submit.disabled = saving;
    updatePreview();
  }
  function render() {
    const preview = state?.server === false;
    root.hidden = !state;
    heading.textContent = tr('自动任务暂停','Pause automatic tasks');
    status.hidden = !preview && !state?.available;
    actions.hidden = !preview && !state?.can_control;
    notice.hidden = Boolean(state?.can_control);
    notice.textContent = preview || state?.available ? tr('暂停与恢复仅供服务器本机管理员操作。','Pause and resume are available to local server administrators.')
      : tr('暂无法读取服务器的暂停状态。','The server pause status is unavailable.');
    for (const scope of scopes) {
      const {label,deadline,resume} = rows[scope];
      label.textContent = tr(...names[scope]);
      deadline.textContent = preview ? tr('由服务器管理','Managed on the server') : scopeStatus(scope);
      resume.hidden = !state?.can_control || !runningDeadline(scope);
      resume.disabled = saving;
      resume.textContent = tr('恢复' + names[scope][0], 'Resume ' + names[scope][1].toLowerCase());
    }
    for (const [scope, button] of Object.entries(pauseButtons)) {
      button.textContent = actionTitle(scope);
      button.disabled = saving || !state?.can_control;
    }
    renderDialog();
  }
  function open(action, scope) {
    if (!state?.can_control || saving) return;
    operation = action;
    target = scope;
    preset.value = '10';
    minutes.value = '';
    failure.textContent = '';
    failure.hidden = true;
    dialog.showModal();
    renderDialog();
  }
  async function load(force = false) {
    if (loading || saving || (!force && performance.now() - sampled < 10000)) return;
    const observed = mutation;
    sampled = performance.now();
    loading = true;
    try {
      const result = await api('watchdog-pause');
      if (observed === mutation) state = result;
    } catch {
      if (observed === mutation && state?.server) state = {server:true, available:false};
    } finally {
      loading = false;
      render();
    }
  }
  preset.onchange = minutes.oninput = updatePreview;
  dialog.oncancel = event => { if (saving) event.preventDefault(); };
  form.onsubmit = async event => {
    event.preventDefault();
    if (saving || !state?.can_control) return;
    const body = {action:operation, scope:target};
    if (operation === 'pause') body.minutes = preset.value === 'custom' ? minutes.valueAsNumber : Number(preset.value);
    saving = true;
    mutation++;
    failure.hidden = true;
    render();
    try {
      state = await api('watchdog-pause', body);
      sampled = performance.now();
      dialog.close();
    } catch (error) {
      failure.textContent = tr('操作未完成。','The operation could not be completed.') + ' ' + error.message;
      failure.hidden = false;
    } finally {
      saving = false;
      render();
    }
  };

  return {load, display(value) { lang = value; render(); }};
}
