/* Read-only code and patch status for the local checkout and synced hosts. */
function mountArchiveProjectStatus(root, {api, language}) {
  let data, localServer, error, pending, sampled = -Infinity, lang = language;
  const expanded = new Set();
  const tr = (zh, en) => lang === 'en' ? en : zh;
  const element = (tag, text) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    return node;
  };
  const date = value => {
    const time = new Date(value * 1000);
    return Number.isFinite(value) && Number.isFinite(time.valueOf())
      ? time.toLocaleString(lang === 'zh' ? 'zh-CN' : 'en-US') : '—';
  };
  function hostCard({host, local, stale, version}) {
    const card = element('section'), header = element('header');
    const role = local ? (localServer ? tr('本机服务器','Local server') : tr('本机','Local computer')) : tr('服务器','Server');
    const heading = element('h3', role + ' · ' + host);
    header.append(heading);
    if (stale) header.append(element('small', tr('同步状态过期', 'Stale snapshot')));
    const fields = element('dl');
    const field = (label, value) => fields.append(element('dt', label), element('dd', value ?? '—'));
    const git = version.git || {};
    field(tr('项目代码版本','Project code version'), version.target);
    field(tr('Git 分支','Git branch'), git.revision ? (git.branch ?? tr('分离 HEAD','Detached HEAD')) : null);
    field(tr('Git 提交','Git commit'), git.revision?.slice(0,12));
    if (git.revision) fields.lastChild.title = git.revision;
    if (git.summary) field(tr('提交说明','Commit subject'), git.summary);
    field(tr('提交时间','Commit time'), date(git.commit_at));
    field(tr('检出更新时间','Checkout updated'), date(git.checkout_at));
    field(tr('当前数据版本','Applied data version'), version.applied);
    field(tr(local ? '本机采样时间' : '服务器快照时间', local ? 'Local sample time' : 'Server snapshot time'),
      date(version.sampled_at));
    const phases = {
      ready:['已就绪','Ready'], pending:['等待升级','Upgrade pending'], partial:['升级尚未完成','Upgrade incomplete'],
      running:['正在执行补丁','Applying patch'], unconfirmed:['等待补丁核对','Awaiting reconciliation'],
      failed:['补丁执行失败','Patch failed'], interrupted:['补丁执行中断','Patch interrupted'],
      uninitialized:['等待登记补丁基线','Patch baseline uninitialized'],
      unavailable:['补丁账本不可用','Patch ledger unavailable'], not_reported:['暂无补丁账本记录','Patch ledger not reported'],
    };
    const state = Object.hasOwn(phases, version.status) ? phases[version.status] : ['未知','Unknown'];
    field(tr('补丁状态','Patch status'), tr(...state));
    if (version.last_applied_patch) {
      field(tr('最近完成补丁','Last completed patch'), version.last_applied_patch + ' · ' + date(version.last_patch_at));
    }
    if (version.attempt != null && ['running','failed','interrupted','unconfirmed'].includes(version.status)) {
      field(tr('当前尝试','Current attempt'), String(version.attempt));
    }
    card.append(header, fields);
    if (version.error) {
      const details = element('details');
      details.open = expanded.has(host);
      details.addEventListener('toggle', () => {
        if (details.open) expanded.add(host);
        else expanded.delete(host);
      });
      details.append(element('summary',tr('查看补丁详情','View patch details')),element('pre',version.error));
      card.append(details);
    }
    const count = Number.isInteger(version.remaining) ? version.remaining : null;
    card.append(element('h4', tr('待应用补丁','Pending patches') + (count === null ? '' : ' · ' + count)));
    const pendingPatches = version.pending_patches ?? (version.patch ? [{id:version.patch,script:version.script}] : []);
    if (pendingPatches.length) {
      const list = element('ul');
      for (const patch of pendingPatches) list.append(element('li', [patch.id,patch.script].filter(Boolean).join(' · ')));
      card.append(list);
    } else {
      card.append(element('p', count === 0 ? tr('暂无待应用补丁。','No pending patches.')
        : tr('待应用补丁清单暂不可用。','The pending patch list is unavailable.')));
    }
    if (version.upstream) {
      const upstream = version.upstream;
      const heading = element('h4', tr('远端版本 · origin/master','Upstream version · origin/master'));
      const fields = element('dl');
      const field = (label, value) => fields.append(element('dt', label), element('dd', value ?? '—'));
      field(tr('远端版本','Upstream version'), upstream.version);
      field(tr('远端提交','Upstream commit'), upstream.revision?.slice(0,12));
      if (upstream.revision) fields.lastChild.title = upstream.revision;
      field(tr('远端采样时间','Upstream sample time'), date(upstream.sampled_at));
      if (upstream.status === 'stale' || (Number.isFinite(upstream.sampled_at) &&
          Date.now() / 1000 - upstream.sampled_at > 180)) {
        field(tr('远端检查状态','Upstream check status'), tr('显示上次成功采样','Showing the last successful sample'));
      }
      if (upstream.status === 'unavailable') {
        field(tr('远端检查状态','Upstream check status'), tr('远端版本暂不可用','Upstream version unavailable'));
      }
      if (upstream.applied) field(tr('计算清单时已应用版本','Applied version at preview'), upstream.applied);
      card.append(heading, fields);
      const patches = upstream.pending_patches;
      card.append(element('h4', tr('升级到远端待应用补丁','Patches required to reach upstream') +
        (patches ? ' · ' + patches.length : '')));
      if (patches?.length) {
        const list = element('ul');
        for (const patch of patches) list.append(element('li', patch.id + ' · ' + patch.script));
        card.append(list);
      } else {
        card.append(element('p', patches ? tr('没有待应用补丁。','No pending patches.')
          : tr('远端补丁清单暂不可用。','The upstream patch list is unavailable.')));
      }
    }
    if (!local && !git.revision) {
      card.append(element('p',tr('这份服务器快照未包含 Git 信息。','This server snapshot does not include Git metadata.')));
    }
    if (count > pendingPatches.length) {
      card.append(element('p',tr('快照只包含部分补丁明细。','This snapshot includes only part of the patch list.')));
    }
    return card;
  }
  function render() {
    const content = [];
    if (error || !data) {
      const notice = element('p',error || tr('正在读取版本信息…','Loading version information…'));
      notice.setAttribute('role','status');
      content.push(notice);
    }
    if (data) {
      const list = element('div');
      list.className = 'archive-project-hosts';
      list.append(...data.map(hostCard));
      if (!localServer && !data.some(host => !host.local)) {
        const empty = element('section');
        empty.append(element('h3',tr('服务器','Server')),
          element('p',tr('等待 Syncthing 同步服务器的版本快照。','Waiting for the server version snapshot from Syncthing.')));
        list.append(empty);
      }
      content.push(list);
    }
    root.replaceChildren(...content);
  }
  async function load(force = true) {
    if (pending || (!force && performance.now() - sampled < 15000)) return;
    sampled = performance.now();
    pending = true;
    if (!data) render();
    try {
      const result = await api('project-status');
      data = result.hosts;
      localServer = result.local_server === true;
      error = '';
    } catch (failure) {
      error = tr('读取版本信息失败。','Could not load version information.') + ' ' + failure.message;
    } finally {
      pending = false;
      render();
    }
  }
  return {load, display(value) { lang = value; render(); }};
}
