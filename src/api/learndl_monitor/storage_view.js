/* Native Storage Insights tab in Project Archive. */
function mountStorageInsights(root, {api, base, lang, reportWarnings}) {
  const el = id => root.getElementById(id);
  const staleAfterDays = 7;
  const staleAfterMs = staleAfterDays * 24 * 60 * 60 * 1000;
  const reportOrigin = new URL(base).origin;
  let disposed = false;
  const sourceKey = 'learndl-storage-source';
  const listHeightKey = 'learndl-storage-list-height';

  const savedSource = localStorage.getItem(sourceKey) || '';
  let selection = savedSource === 'local' || /^remote:.+/.test(savedSource) ? savedSource : '';
  let latest, loaded, refreshing = false, pending = '', requestError = '';
  let completedScan;
  let scanRequested = false;
  let sourceOptions = '', view = 0, reportTimer;
  const words = {
    title: ['存储洞察', 'Storage Insights'], sourceLabel: ['计算机', 'Computer'],
    local: ['本机', 'Local'], unavailable: ['等待同步', 'Waiting for sync'],
    report: ['存储报告', 'Storage report'],
    loadingSources: ['正在读取报告来源…', 'Loading report sources…'],
    loadingReport: ['正在加载报告…', 'Loading report…'],
    reportFailed: ['暂时无法显示这份报告。', 'This report could not be displayed.'],
    retry: ['重试', 'Retry'],
    scan: ['重新扫描', 'Rescan'], email: ['发送当前报告', 'Email current report'],
    emailLabel: ['扫描后发送邮件', 'Email after scan'], progress: ['扫描记录', 'Scan log'],
    emailProgress: ['邮件记录', 'Email log'],
    busy: ['正在处理', 'Working'], localEmpty: ['暂无本机报告。请重新扫描。', 'No local report yet. Start a scan.'],
    remoteEmpty: ['等待 Syncthing 同步这台计算机的报告。', 'Waiting for Syncthing to sync this computer’s report.'],
    newReport: ['查看新版', 'View newer report'], finished: ['扫描完成', 'Scan completed'],
    partial: ['部分统计', 'Partial scan'], outdated: ['正在查看上一版', 'Viewing previous report'],
    confirm: ['将发送当前报告邮件，是否继续？', 'Send the current report by email?'],
    fetchError: ['无法获取存储洞察状态', 'Could not load storage status'],
    actionError: ['操作未能启动', 'Could not start the operation'],
    sending: ['正在发送当前报告…', 'Sending current report…'],
    sent: ['邮件已发送', 'Email sent'],
    mailError: ['邮件发送失败', 'Email delivery failed'],
    scanMailError: ['报告已生成，但邮件发送失败', 'Report generated; email delivery failed'],
  };
  const t = key => words[key][lang === 'en' ? 1 : 0];
  function renderLabels() {
    for (const id of ['scan', 'email', 'emailLabel', 'newReport', 'sourceLabel']) el(id).textContent = t(id);
    el('retry-report').textContent = t('retry');
    el('report').title = t('report');
    renderReportState();
  }
  function reportLanguage() {
    if (loaded) el('report').contentWindow?.postMessage(
      {type: 'learndl-storage-language', language: lang}, loaded.remote ? '*' : reportOrigin);
  }
  function renderReportState() {
    el('report-state').hidden = Boolean(latest && (!loaded || loaded.ready));
    el('retry-report').hidden = !loaded?.failed;
    el('report-status').textContent = t(!latest ? 'loadingSources' : loaded?.failed ? 'reportFailed' : 'loadingReport');
  }
  function showReport(key, remote, url, info) {
    clearTimeout(reportTimer);
    loaded = {key, remote, url, info, view: String(++view), ready: false};
    const report = el('report');
    report.hidden = true;
    report.style.height = '';
    if (remote) report.setAttribute('sandbox', 'allow-scripts');
    else report.removeAttribute('sandbox');
    // Give retries and new local snapshots a fresh document, including when their report path is the same.
    const address = new URL(url, window.location.href);
    address.searchParams.set('archive', '1');
    address.searchParams.set('view', loaded.view);
    address.searchParams.set('lang', lang);
    address.searchParams.set('listHeight', localStorage.getItem(listHeightKey) || '');
    report.src = address.href;
    reportTimer = setTimeout(() => {
      loaded.failed = true;
      renderReportState();
    }, 15000);
    renderReportState();
  }
  function receiveMessage(event) {
    const report = el('report');
    const message = event.data;
    if (!loaded || event.source !== report.contentWindow ||
        event.origin !== (loaded.remote ? 'null' : reportOrigin) ||
        message?.view !== loaded.view) return;
    if (message.type === 'learndl-storage-size') {
      if (Number.isSafeInteger(message.height) && message.height > 0 && message.height <= 20000) {
        report.style.height = message.height + 'px';
      }
      return;
    }
    if (message.type === 'learndl-storage-list-height') {
      if (message.height === null) {
        localStorage.removeItem(listHeightKey);
      } else if (Number.isSafeInteger(message.height) && message.height >= 240 && message.height <= 1600) {
        localStorage.setItem(listHeightKey, String(message.height));
      }
      return;
    }
    if (loaded.ready || message.type !== 'learndl-storage-ready') return;
    if (message.language !== lang) {
      reportLanguage();
      return;
    }
    clearTimeout(reportTimer);
    loaded.finishedAt = Number.isFinite(message.finishedAt) ? message.finishedAt : Date.parse(loaded.info?.finished);
    loaded.ready = true;
    loaded.failed = false;
    report.hidden = false;
    render();
  }
  window.addEventListener('message', receiveMessage);
  function loadRemote(info) {
    const url = base + '/remote/' + encodeURIComponent(info.id) + '?revision=' + encodeURIComponent(info.revision);
    showReport(info.revision, true, url, info);
  }
  function render() {
    if (!latest) return;
    const sources = latest.sources || [];
    const own = sources.find(source => source.source_host === latest.local_host);
    const others = sources.filter(source => source !== own)
      .sort((a, b) => a.source_host.localeCompare(b.source_host));
    if (!selection) {
      const newest = others.length && others.reduce((a, b) => Date.parse(a.finished) >= Date.parse(b.finished) ? a : b);
      selection = latest.snapshot || own || !newest ? 'local' : 'remote:' + newest.id;
    }
    if (own && selection === 'remote:' + own.id) {
      selection = 'local';
      localStorage.setItem(sourceKey, selection);
    }
    const local = selection === 'local';
    const useSnapshot = local && !!latest.snapshot;
    const info = local ? (useSnapshot ? null : own) : others.find(source => 'remote:' + source.id === selection);
    const choices = [['local', latest.local_host ? latest.local_host + ' (' + t('local') + ')' : t('local')],
      ...others.map(source => ['remote:' + source.id, source.source_host])];
    if (!local && !info) choices.push([selection, selection.slice(7) + ' · ' + t('unavailable')]);
    const signature = JSON.stringify(choices);
    const source = el('source');
    if (signature !== sourceOptions) {
      source.replaceChildren(...choices.map(([id, name]) => {
        const option = document.createElement('option');
        option.value = id;
        option.textContent = name;
        return option;
      }));
      sourceOptions = signature;
    }
    source.disabled = false;
    source.value = selection;
    el('local-tools').hidden = !local;
    el('scan').disabled = latest.busy || pending;
    const emailAvailable = local && latest.email_available;
    el('email').hidden = el('email-setting').hidden = !emailAvailable;
    el('email').disabled = !emailAvailable || latest.busy || pending || !latest.snapshot;
    el('emailAfter').disabled = !emailAvailable || latest.busy || pending;
    const activity = el('activity');
    const mailActivity = (pending || latest.action) === 'email';
    activity.hidden = !local || !(scanRequested || mailActivity);
    if (!latest.busy && completedScan !== latest.scan_revision) {
      if (completedScan !== undefined) activity.open = false;
      completedScan = latest.scan_revision;
    }
    el('summary').textContent = t(mailActivity ? 'emailProgress' : 'progress');
    if (latest.busy || pending) el('summary').textContent += ' · ' + t('busy');
    const progress = el('progress');
    const atBottom = progress.scrollHeight - progress.scrollTop - progress.clientHeight < 30;
    const lines = latest.progress.map(localProgress).join('\n');
    if (progress.textContent !== lines) {
      progress.textContent = lines;
      if (atBottom) progress.scrollTop = progress.scrollHeight;
    }
    el('error').textContent = requestError || (local ? localError(latest.error) : '');
    const available = useSnapshot || !!info;
    el('empty').hidden = available;
    el('empty').textContent = t(local ? 'localEmpty' : 'remoteEmpty');
    if (!available) {
      clearTimeout(reportTimer);
      el('report').hidden = true;
      if (loaded) el('report').removeAttribute('src');
      loaded = undefined;
    } else if (info && loaded?.info?.id !== info.id) {
      loadRemote(info);
    } else if (useSnapshot && (loaded?.remote !== false || loaded.key !== latest.revision)) {
      showReport(latest.revision, false, base + '/snapshot/');
    }
    renderReportState();
    renderRemoteStatus(info);
  }
  function localError(message) {
    if (message === words.mailError.join(' / ')) return t('mailError');
    if (message === words.scanMailError.join(' / ')) return t('scanMailError');
    return message;
  }
  function localProgress(line) {
    for (const key of ['sending', 'sent', 'mailError', 'scanMailError']) {
      if ([...words[key], words[key].join(' / ')].includes(line)) return t(key);
    }
    if (lang === 'en') return line;
    return line
      .replace(/^Scanning project storage: /, '正在扫描：')
      .replace(/^Scanned ([\d,]+) entries: /, '已扫描 $1 个条目：')
      .replace(/^Scan complete: ([\d,]+) entries, (.*), ([\d,]+) errors$/, '扫描完成 · $1 个条目 · $2 · $3 个错误')
      .replace(/^Storage report saved: /, '报告已保存：')
      .replace(/^Sending report email…$/, '正在发送报告邮件…')
      .replace(/^Storage report email sent successfully\.$/, '报告邮件已发送。');
  }
  function reportIsOld() {
    return loaded?.ready && Date.now() - loaded.finishedAt >= staleAfterMs;
  }
  function canRescan() {
    return selection === 'local' && !disposed && !pending && !latest?.busy && reportIsOld();
  }
  function rescanReport(finishedAt) {
    if (!canRescan() || loaded.finishedAt !== finishedAt) return;
    return submit('scan');
  }
  function renderRemoteStatus(info) {
    const shown = loaded?.info;
    const stale = info && shown?.revision !== info.revision;
    el('newReport').hidden = !stale;
    const warnings = [];
    if (shown?.warnings?.partial) warnings.push(shown.warnings.partial);
    const newer = stale && info.warnings?.newer;
    if (newer) {
      const displayed = shown?.warnings?.displayed_finished;
      warnings.push(displayed ? {...newer, fields:[displayed, ...newer.fields]} : newer);
    }
    if (reportIsOld()) {
      const host = selection === 'local' ? latest.local_host : shown.source_host;
      warnings.push({
        id:'storage-age:' + selection, level:'warning', source:[host, host],
        title:[`存储报告距扫描完成已满 ${staleAfterDays} 天`, `Storage scan is at least ${staleAfterDays} days old`],
        fields:[{label:['扫描完成', 'Scan completed'], timestamp:loaded.finishedAt / 1000}],
        solutions:canRescan() ? [{id:'rescan', label:words.scan, operation:'rescan_storage', target:loaded.finishedAt}] : [],
      });
    }
    reportWarnings(warnings);
    el('sourceInfo').hidden = !shown;
    if (!shown) return;
    const date = new Date(shown.finished);
    const finished = Number.isNaN(+date) ? shown.finished :
      date.toLocaleString(lang === 'zh' ? 'zh-CN' : 'en-US', {dateStyle: 'medium', timeStyle: 'short'});
    el('sourceInfo').textContent = [t('finished') + ' ' + finished, shown.complete ? '' : t('partial'), stale ? t('outdated') : ''].filter(Boolean).join(' · ');
    el('sourceInfo').title = shown.finished;
  }


  async function refresh() {
    if (refreshing) return;
    refreshing = true;
    try {
      const result = await api('storage/status');
      if (disposed) return;
      latest = result;
      if (!pending) requestError = '';
      render();
    } catch (error) {
      el('error').textContent = t('fetchError') + ' (' + error.message + ')';
    } finally {
      refreshing = false;
    }
  }
  async function submit(action) {
    if (action === 'email' && !confirm(t('confirm'))) return;
    pending = action;
    requestError = '';
    if (action === 'scan') {
      scanRequested = true;
    }
    el('activity').open = true;
    render();
    try {
      await api('storage/' + action, {email:Boolean(latest?.email_available && el('emailAfter').checked)});
      await refresh();
    } catch (error) {
      requestError = t('actionError') + ' (' + error.message + ')';
    } finally {
      pending = '';
      render();
    }
  }
  el('source').onchange = () => {
    selection = el('source').value;
    localStorage.setItem(sourceKey, selection);
    requestError = '';
    render();
  };
  el('newReport').onclick = () => {
    const info = latest?.sources?.find(source => source.id === loaded?.info?.id);
    if (info) { loadRemote(info); renderRemoteStatus(info); }
  };
  el('retry-report').onclick = () => {
    if (loaded?.failed) showReport(loaded.key, loaded.remote, loaded.url, loaded.info);
  };
  el('emailAfter').checked = localStorage.getItem('learndl-storage-email-after') !== 'false';
  el('emailAfter').onchange = event => localStorage.setItem('learndl-storage-email-after', String(event.target.checked));
  el('scan').onclick = () => submit('scan');
  el('email').onclick = () => submit('email');
  function display(language) {
    if (lang === language) return;
    lang = language;
    renderLabels();
    render();
    if (loaded?.ready) reportLanguage();
  }
  renderLabels();
  const polling = setInterval(() => { if (!root.host.closest('[hidden]')) refresh(); }, 1000);
  return {display, load:refresh, rescanReport, dispose() {
    disposed = true;
    clearInterval(polling);
    clearTimeout(reportTimer);
    window.removeEventListener('message', receiveMessage);
  }};
}
