/* Enhance the embedded view of both current and previously saved storage snapshots. */
(() => {
  const words = {
    title: ['扫描报告', 'Scan report'], storageDetails: ['存储详情', 'Storage details'],
    source: ['来源', 'Source'], root: ['扫描目录', 'Scan root'],
    usage: ['项目占用', 'Project usage'], free: ['磁盘可用', 'Disk free'], total: ['磁盘容量', 'Disk capacity'],
    filesystems: ['文件系统', 'Filesystems'], missing: ['预期的绑定挂载缺失', 'Expected bind mount missing'],
    'wrong-source': ['绑定挂载来源不符', 'Unexpected bind source'],
    unverified: ['无法核实挂载信息', 'Mount information unavailable'],
    changed: ['扫描期间挂载发生变化', 'Mount changed during scan'],
    entries: ['扫描条目', 'Entries scanned'], complete: ['扫描完整', 'Complete'], incomplete: ['部分统计', 'Partial scan'],
    age: ['距扫描完成', 'Time since scan'], started: ['开始', 'Started'], finished: ['完成', 'Finished'], notes: ['统计口径', 'How storage is measured'],
    explanation: [
      '占用量按已分配的磁盘块计算，包含目录自身。父目录已计入所有下级内容，请勿重复相加。符号链接不跟随，硬链接按扫描顺序只计一次占用。文件数按普通文件路径统计，硬链接各路径分别计数，目录和符号链接不计。日期范围取文件名末尾有效的 YYYYMMDD，包含深层文件，无日期文件不参与统计。部分统计条目的文件数和日期范围可能不完整。扫描期间文件可能变化。统计含挂载目录，磁盘可用空间仅指扫描根目录所在文件系统。',
      '',
    ],
    localBrowse: ['展开可读取扫描时保存的下级条目。', 'Expand to browse deeper entries from this scan.'],
    remoteBrowse: ['服务器报告可浏览至已收录的目录层级。', 'Browse the directory levels included in the server report.'],
    pathFilters: ['路径搜索与排序', 'Path search and sorting'], directoryList: ['目录列表', 'Directory listing'],
    listHeight: ['调整列表高度', 'Resize list height'],
    search: ['搜索已载入路径', 'Search loaded paths'], placeholder: ['例如 DataBase 或 gru', 'e.g. DataBase or gru'],
    sort: ['排序', 'Sort by'], sizeOrder: ['占用量从大到小', 'Size (largest first)'], nameOrder: ['路径名称', 'Path name'],
    hidden: ['隐藏以 . 或 ~ 开头的名称', 'Hide names starting with . or ~'],
    expand: ['全部展开', 'Expand all'], collapse: ['全部折叠', 'Collapse all'],
    item: ['名称', 'Name'], size: ['占用量', 'Size'], share: ['占上级比例', 'Share of parent'],
    file: ['文件', 'File'], link: ['链接', 'Link'], rowIncomplete: ['统计不完整', 'Incomplete'],
    multipleFiles: ['多个文件', 'Multiple files'],
    more: ['加载下一级', 'Load next level'], loading: ['加载中…', 'Loading…'],
    retry: ['加载失败，重试', 'Load failed — retry'],
    errors: ['扫描错误', 'Scan errors'], errorLimit: ['最多显示前 100 条错误。', 'Showing up to the first 100 errors.'],
  };
  let lang = 'en';
  const view = new URLSearchParams(window.location.search);
  const viewId = view.get('view');
  const parentOrigin = view.get('archive') === '1' ? storageParentOrigin : window.location.origin;
  const embedded = viewId !== null && window.parent !== window;
  function notify(type, fields) {
    if (embedded) window.parent.postMessage({type, view: viewId, ...fields}, parentOrigin);
  }
  const translated = [];
  const t = key => words[key][lang === 'zh' ? 0 : 1];
  function bind(node, key, transform = value => value) {
    translated.push(() => { node.textContent = transform(t(key)); });
    return node;
  }
  function element(name, className, value) {
    const node = document.createElement(name);
    if (className) node.className = className;
    if (value !== undefined) node.textContent = value;
    return node;
  }
  function labeledValue(label, value, container) {
    if (!value) return;
    const line = element('p');
    const caption = bind(element('span'), label, text => text + ' · ');
    line.append(caption, document.createTextNode(value));
    if (['started', 'finished'].includes(label)) {
      line.title = value;
      const date = new Date(value);
      if (!Number.isNaN(+date)) translated.push(() => {
        line.lastChild.textContent = date.toLocaleString(lang === 'zh' ? 'zh-CN' : 'en-US',
          {dateStyle: 'medium', timeStyle: 'short'});
      });
    }
    container.append(line);
  }

  const header = document.querySelector('header');
  const tree = document.querySelector('.tree');
  const footer = document.querySelector('footer');
  if (!header || !tree || !footer) return;
  // The stable standalone report labels also recover summary fields from legacy HTML.
  const lines = [...header.querySelectorAll(':scope > p')].map(node => node.textContent.trim());
  const field = label => lines.find(line => line.startsWith(label + ': '))?.slice(label.length + 2);
  const [usage, status, entries] = (field('Project usage') || '').split(' · ');
  const [total, free] = (field('Root filesystem') || '').split(' · ');
  const [started, finished] = (field('Started') || '').split(' · Finished: ');
  const scanReport = element('details', 'scan-report');
  scanReport.open = true;
  const heading = element('summary', 'report-heading');
  heading.append(bind(element('span', 'report-title'), 'title'));
  if (status) {
    const partial = status !== 'Status: Complete';
    heading.append(bind(element('span', 'report-status' + (partial ? ' partial' : '')), partial ? 'incomplete' : 'complete'));
  }
  const metrics = element('dl', 'report-metrics');
  for (const [key, value] of Object.entries({
    usage, free: free?.replace(/^Free /, ''), total: total?.replace(/^total /, ''), entries: entries?.replace(/^Scanned entries: /, ''),
  })) {
    if (!value) continue;
    const tile = element('div');
    tile.append(bind(element('dt'), key), element('dd', '', value));
    metrics.append(tile);
  }
  const details = element('div', 'report-meta');
  let source = field('Source');
  if (!source) {
    const metadata = document.getElementById('storage-metadata');
    try { source = JSON.parse(metadata?.textContent || '{}').source_host; } catch { /* Legacy snapshot. */ }
  }
  labeledValue('source', source, details);
  labeledValue('root', field('Root'), details);
  labeledValue('started', started, details);
  labeledValue('finished', finished, details);
  const finishedAt = Date.parse(finished);
  if (Number.isFinite(finishedAt)) {
    const age = element('p', 'scan-age'), value = element('time');
    value.dateTime = finished;
    age.append(bind(element('span'), 'age', text => text + ' · '), value);
    details.append(age);
    function updateAge() {
      const minutes = Math.max(0, Math.floor((Date.now() - finishedAt) / 60000));
      const hours = Math.floor(minutes / 60), days = Math.floor(hours / 24);
      if (lang === 'zh') {
        value.textContent = days ? days + ' 天 ' + hours % 24 + ' 小时' :
          hours ? hours + ' 小时 ' + minutes % 60 + ' 分钟' : minutes ? minutes + ' 分钟' : '不到 1 分钟';
      } else {
        value.textContent = days ? days + 'd ' + hours % 24 + 'h' :
          hours ? hours + 'h ' + minutes % 60 + 'm' : minutes ? minutes + 'm' : 'Less than 1 minute';
      }
    }
    translated.push(updateAge);
    setInterval(updateAge, 60000);
    document.addEventListener('visibilitychange', () => { if (!document.hidden) updateAge(); });
  }
  const filesystems = header.querySelector('#filesystems');
  for (const term of filesystems?.querySelectorAll('[data-term]') || []) bind(term, term.dataset.term);
  const notes = element('details', 'report-notes');
  const explanation = lines.find(line => line.startsWith('Sizes use allocated disk blocks')) || '';
  notes.append(bind(element('summary'), 'notes'));
  if (explanation) notes.append(bind(element('p'), 'explanation', value => {
    if (!value) return explanation;
    if (filesystems) value = value.replace('磁盘可用空间仅指扫描根目录所在文件系统。', '可用空间按文件系统分别列出。');
    return explanation.includes('RCQuant year totals') ? value + ' RCQuant 年度汇总仅统计数据集直属的带日期文件，其余内容计入数据集总量。' : value;
  }));
  const browse = document.getElementById('browse-status');
  if (browse) notes.append(bind(browse, storageBase ? 'localBrowse' : 'remoteBrowse'));
  const actions = element('div', 'report-actions');
  for (const id of ['search', 'sort', 'hide-special']) {
    const input = document.getElementById(id);
    if (!input) continue;
    const label = input.closest('label');
    const caption = bind(element('span'), id === 'hide-special' ? 'hidden' : id);
    if (id === 'search') translated.push(() => { input.placeholder = t('placeholder'); });
    if (id === 'sort') {
      for (const [value, key] of [['size', 'sizeOrder'], ['name', 'nameOrder']]) {
        const option = input.querySelector(`[value="${value}"]`);
        if (option) bind(option, key);
      }
    }
    label.replaceChildren(...(id === 'hide-special' ? [input, caption] : [caption, input]));
    actions.append(label);
  }
  const filters = element('details', 'report-filters');
  filters.append(bind(element('summary'), 'pathFilters'), actions);
  const storageDetails = element('details', 'storage-details');
  storageDetails.open = true;
  tree.before(storageDetails);
  const listing = element('details', 'directory-list');
  listing.open = true;
  storageDetails.append(bind(element('summary', 'report-heading'), 'storageDetails'), filters, listing);
  const treeActions = element('div', 'report-actions');
  const heightHandle = element('div', 'directory-resize-edge');
  listing.append(bind(element('summary'), 'directoryList'), treeActions, tree, heightHandle);
  for (const id of ['expand', 'collapse']) {
    const button = document.getElementById(id);
    if (button) treeActions.append(bind(button, id));
  }
  tree.id = 'storage-directory-rows';
  tree.tabIndex = 0;
  translated.push(() => {
    tree.setAttribute('aria-label', t('directoryList'));
    heightHandle.setAttribute('aria-label', t('listHeight'));
  });
  let preferredHeight = Number(view.get('listHeight')) || null;
  bindPanelResize(heightHandle, tree, {
    axis: 'y', property: '--list-height', min: 240, max: () => 1600,
    read: () => preferredHeight,
    save: height => {
      preferredHeight = height;
      notify('learndl-storage-list-height', {height});
    },
  });
  scanReport.append(heading, metrics, ...(filesystems ? [filesystems] : []), details, notes);
  header.replaceChildren(scanReport);
  const columns = element('div', 'tree-head');
  for (const key of ['item', 'size', 'share']) columns.append(bind(element('span'), key));
  tree.prepend(columns);
  const errors = footer.querySelector('h2')?.textContent.split(': ').at(-1);
  if (errors !== undefined) {
    const errorDetails = element('details');
    errorDetails.append(bind(element('summary'), 'errors', label => label + ' · ' + errors));
    if (errors !== '0') errorDetails.append(bind(element('p'), 'errorLimit'), footer.querySelector('ul'));
    footer.replaceChildren(errorDetails);
  }
  scanReport.append(footer);

  const descriptions = new WeakMap();
  function localizeRows() {
    for (const label of tree.querySelectorAll('.entry-row > span:first-child, summary > span:first-child')) {
      if (label.querySelector('.node-name')) continue;
      const text = [...label.childNodes].filter(node => node.nodeType === Node.TEXT_NODE);
      if (!text.length) continue;
      const name = element('span', 'node-name', text.map(node => node.textContent).join('').trim());
      name.title = name.textContent;
      text[0].replaceWith(name);
      for (const node of text.slice(1)) node.remove();
    }
    for (const badge of tree.querySelectorAll('.kind')) {
      const key = badge.closest('.year') ? 'multipleFiles' : ['Link', '链接'].includes(badge.textContent) ? 'link' : 'file';
      if (badge.textContent !== t(key)) badge.textContent = t(key);
    }
    for (const warning of tree.querySelectorAll('strong')) {
      if (warning.textContent !== t('rowIncomplete')) warning.textContent = t('rowIncomplete');
    }
    for (const description of tree.querySelectorAll('.description')) {
      if (!descriptions.has(description)) descriptions.set(description, description.textContent);
      const original = descriptions.get(description);
      const text = lang === 'zh' ? original.replace(' files', ' 个文件').replace('Dates:', '日期') :
        original.replace(/^1 files\b/, '1 file');
      if (description.textContent !== text) description.textContent = text;
      description.title = text;
    }
    for (const button of tree.querySelectorAll('.load-next')) {
      const reason = button.textContent.match(/^Load failed — retry \((.*)\)$/)?.[1];
      if (reason) button.dataset.reason = reason;
      const failure = button.dataset.reason;
      const label = button.disabled ? t('loading') : failure ? t('retry') + ' (' + failure + ')' : t('more');
      if (button.textContent !== label) button.textContent = label;
      button.title = failure || '';
    }
  }
  // Lazy browsing adds rows and updates its button in the existing report script.
  if (storageBase) {
    const observer = new MutationObserver(() => {
      observer.disconnect();
      localizeRows();
      observer.observe(tree, {childList: true, subtree: true, attributes: true, attributeFilter: ['disabled']});
    });
    observer.observe(tree, {childList: true, subtree: true, attributes: true, attributeFilter: ['disabled']});
  }
  function setLanguage(language) {
    lang = language;
    document.documentElement.lang = lang;
    document.title = t('title');
    translated.forEach(update => update());
    localizeRows();
  }
  function applyLanguage(language) {
    setLanguage(language);
    notify('learndl-storage-ready', {language, finishedAt});
  }
  window.addEventListener('message', event => {
    if (event.source !== window.parent || event.origin !== parentOrigin) return;
    if (event.data?.type === 'learndl-storage-language' && ['zh', 'en'].includes(event.data.language)) {
      applyLanguage(event.data.language);
    }
  });
  if (embedded) {
    document.documentElement.classList.add('fitted-report');
    let lastHeight = 0;
    const observer = new ResizeObserver(() => requestAnimationFrame(() => {
      const height = Math.ceil(document.body.getBoundingClientRect().height);
      if (height > 0 && height !== lastHeight) {
        lastHeight = height;
        notify('learndl-storage-size', {height});
      }
    }));
    observer.observe(document.body);
  }
  applyLanguage(view.get('lang') === 'zh' ? 'zh' : 'en');
})();
