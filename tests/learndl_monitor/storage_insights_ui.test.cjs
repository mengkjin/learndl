const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const script = fs.readFileSync(path.join(__dirname, '../../src/api/learndl_monitor/storage_view.js'), 'utf8');

function page(remembered = '', search = '') {
  const elements = new Map();
  const requests = [];
  const state = {
    busy: false, error: '', snapshot: '', progress: [], revision: 0, local_host: 'laptop',
    action: '', scan_revision: 0, email_available: true,
    sources: [{ id: 'server', source_host: 'server', finished: '2026-11-23T10:00:00+00:00', complete: true, revision: 'first' }],
  };
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      hidden: false, textContent: '', parentElement: {}, style: {},
      scrollHeight: 0, scrollTop: 0, clientHeight: 0,
      replaceChildren(...children) { this.children = children; },
      setAttribute(name, value) { this[name] = value; },
      removeAttribute(name) { delete this[name]; },
    });
    return elements.get(id);
  }
  const values = new Map([['learndl-storage-source', remembered]]);
  const messages = [];
  const listeners = new Map();
  const timers = new Map();
  let timerId = 0;
  element('report').contentWindow = { postMessage: (message, target) => messages.push({ message, target }) };
  const context = vm.createContext({
    document: { querySelector: selector => selector === '#language, #lang' ? element('language') : null, getElementById: element, documentElement: {}, createElement: () => ({}) },
    localStorage: {
      getItem: key => values.get(key), setItem: (key, value) => values.set(key, value),
      removeItem: key => values.delete(key),
    },
    setInterval() {}, confirm: () => true, URL, URLSearchParams,
    setTimeout(callback) { timers.set(++timerId, callback); return timerId; },
    clearTimeout(id) { timers.delete(id); },
    window: { location: new URL('http://127.0.0.1:8505/storage' + search),
      addEventListener(name, callback) { listeners.set(name, callback); } },
    history: { replaceState() {} },
    api: async (url, body) => {
      requests.push({ url, body });
      await Promise.resolve();
      return structuredClone(state);
    },
  });
  context.location = context.window.location;
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../../src/api/learndl_monitor/navigation.js'), 'utf8'), context);
  vm.runInContext(script, context);
  vm.runInContext(`
    const storage = mountStorageInsights(document, {
      api, base:'http://127.0.0.1:8503/example', lang:monitorNavigation.language(),
      reportWarnings:entries => window.monitorWarnings?.setSpecific(entries),
    });
    const refresh = storage.load;
    refresh();
  `, context);
  function select(source) {
    element('source').value = source;
    element('source').onchange();
  }
  function ready(overrides = {}) {
    const report = element('report');
    const params = new URL(report.src, context.location).searchParams;
    listeners.get('message')({
      source: report.contentWindow, origin: report.sandbox ? 'null' : new URL(report.src).origin,
      data: {type: 'learndl-storage-ready', view: params.get('view'), language: params.get('lang')},
      ...overrides,
    });
  }
  return { state, element, context, requests, messages, values, select, ready, timers };
}

const settle = () => new Promise(resolve => setImmediate(resolve));

test('a completed rescan collapses the scan log once and keeps its contents', async () => {
  const app = page('local');
  app.state.progress = ['Previous scan'];
  await settle();
  assert.equal(app.element('activity').hidden, true);
  app.element('scan').onclick();
  assert.equal(app.element('activity').open, true);
  app.state.action = 'scan';
  app.state.busy = true;
  app.state.progress = ['Scanning project storage: /project'];
  await settle();
  assert.equal(app.element('activity').open, true);
  assert.match(app.element('summary').textContent, /扫描记录/);
  app.state.busy = false;
  app.state.scan_revision = 1;
  app.state.progress = ['Scan complete: 7 entries, 4.00 KiB, 0 errors'];
  await vm.runInContext('refresh()', app.context);
  assert.equal(app.element('activity').open, false);
  assert.equal(app.element('activity').hidden, false);
  assert.match(app.element('progress').textContent, /扫描完成/);
  app.element('activity').open = true;
  await vm.runInContext('refresh()', app.context);
  assert.equal(app.element('activity').open, true);
});

test('email controls and scan email requests respect the machine setting', async () => {
  const app = page('local');
  app.state.email_available = false;
  app.state.snapshot = 'local.html';
  await settle();
  assert.equal(app.element('email').hidden, true);
  assert.equal(app.element('email-setting').hidden, true);
  assert.equal(app.element('emailAfter').checked, true);
  await app.element('scan').onclick();
  const scan = app.requests.find(request => request.url.endsWith('/scan'));
  assert.deepEqual(JSON.parse(JSON.stringify(scan.body)), { email: false });
});

test('remote default, update notification and explicit reload preserve reading position', async () => {
  const app = page();
  await settle();
  assert.equal(app.element('source').value, 'remote:server');
  assert.equal(app.element('report').sandbox, 'allow-scripts');
  app.ready();
  const previous = app.element('report').src;
  app.state.sources[0].revision = 'second';
  await vm.runInContext('refresh()', app.context);
  assert.equal(app.element('report').src, previous);
  assert.equal(app.element('report').hidden, false);
  assert.equal(app.element('newReport').hidden, false);
  app.element('newReport').onclick();
  assert.notEqual(app.element('report').src, previous);
  assert.equal(app.element('newReport').hidden, true);
  app.select('local');
  await settle();
  assert.equal(app.element('report').hidden, true);
  assert.equal(app.element('local-tools').hidden, false);
  assert.equal(app.values.get('learndl-storage-source'), 'local');
  assert.ok(app.requests.every(request => request.url.endsWith('/status')));
});

test('remembered remote source wins over an existing local snapshot', async () => {
  const app = page('remote:server');
  app.state.snapshot = 'local.html';
  await settle();
  assert.equal(app.element('source').value, 'remote:server');
  assert.equal(app.element('local-tools').hidden, true);
});

test('language from the console and language changes reach a sandboxed report without reloading it', async () => {
  const app = page('', '?lang=en');
  await settle();
  assert.equal(app.element('sourceLabel').textContent, 'Computer');
  const report = app.element('report');
  const address = report.src;
  assert.match(address, /lang=en/);
  app.ready();
  vm.runInContext("storage.display('zh')", app.context);
  assert.equal(app.element('sourceLabel').textContent, '计算机');
  assert.equal(app.messages.at(-1).message.language, 'zh');
  assert.equal(app.messages.at(-1).target, '*');
  assert.equal(report.src, address);
});

test('remembered computer stays selected when its report is temporarily unavailable', async () => {
  const app = page('remote:server');
  const remote = app.state.sources[0];
  app.state.sources = [];
  await settle();
  assert.equal(app.element('source').value, 'remote:server');
  assert.equal(app.element('empty').hidden, false);
  assert.match(app.element('empty').textContent, /Syncthing/);
  app.state.sources = [remote];
  await vm.runInContext('refresh()', app.context);
  assert.equal(app.element('empty').hidden, true);
  assert.match(app.element('report').src, /remote\/server/);
});

test('the local computer uses its snapshot when available and appears only once', async () => {
  const app = page('remote:laptop');
  app.state.sources.push({...app.state.sources[0], id: 'laptop', source_host: 'laptop'});
  await settle();
  assert.equal(app.element('source').value, 'local');
  assert.equal(app.values.get('learndl-storage-source'), 'local');
  assert.deepEqual(app.element('source').children.map(option => option.value), ['local', 'remote:server']);
  assert.match(app.element('report').src, /remote\/laptop/);
  assert.equal(app.element('local-tools').hidden, false);
  app.state.snapshot = 'local.html';
  await vm.runInContext('refresh()', app.context);
  assert.match(app.element('report').src, /snapshot/);
  assert.equal(app.element('report').sandbox, undefined);
});

test('report stays hidden until the selected view and language are ready', async () => {
  const app = page();
  app.state.snapshot = 'local.html';
  await settle();
  const report = app.element('report');
  const old = new URL(report.src).searchParams.get('view');
  assert.equal(report.hidden, true);
  app.select('remote:server');
  assert.equal(app.values.get('learndl-storage-source'), 'remote:server');
  app.ready({data: {type: 'learndl-storage-ready', view: old, language: 'zh'}});
  assert.equal(report.hidden, true);
  app.ready({origin: 'http://invalid.test'});
  assert.equal(report.hidden, true);
  vm.runInContext("storage.display('en')", app.context);
  app.ready();
  assert.equal(report.hidden, true);
  assert.equal(app.messages.at(-1).message.language, 'en');
  const current = new URL(report.src).searchParams.get('view');
  app.ready({data: {type: 'learndl-storage-ready', view: current, language: 'en'}});
  assert.equal(report.hidden, false);
  assert.equal(app.element('report-state').hidden, true);
  app.select('local');
  assert.equal(report.hidden, true);
  app.ready();
  assert.equal(report.hidden, false);
});

test('only the active report can set its frame height and remember a valid list height', async () => {
  const app = page('remote:server');
  app.state.snapshot = 'local.html';
  await settle();
  const report = app.element('report');
  const view = new URL(report.src).searchParams.get('view');
  app.ready();
  app.ready({data: {type: 'learndl-storage-size', view, height: 1400}});
  assert.equal(report.style.height, '1400px');
  app.ready({data: {type: 'learndl-storage-size', view, height: 0}});
  assert.equal(report.style.height, '1400px');
  app.ready({data: {type: 'learndl-storage-list-height', view, height: 1000}});
  app.ready({data: {type: 'learndl-storage-list-height', view, height: 2000}});
  app.select('local');
  assert.equal(report.style.height, '');
  assert.equal(new URL(report.src).searchParams.get('listHeight'), '1000');
  app.ready({data: {type: 'learndl-storage-size', view, height: 500}});
  assert.equal(report.style.height, '');
  const localView = new URL(report.src).searchParams.get('view');
  app.ready({data: {type: 'learndl-storage-list-height', view: localView, height: null}});
  app.select('remote:server');
  assert.equal(new URL(report.src).searchParams.get('listHeight'), '');
});

test('a report that fails to initialize can be retried', async () => {
  const app = page();
  await settle();
  const address = app.element('report').src;
  app.timers.values().next().value();
  assert.equal(app.element('retry-report').hidden, false);
  app.element('retry-report').onclick();
  assert.notEqual(app.element('report').src, address);
  assert.equal(app.element('retry-report').hidden, true);
  app.ready();
  assert.equal(app.element('report').hidden, false);
});

test('remote report warnings track the displayed partial report and the available revision', async () => {
  const app = page();
  const feed = [];
  vm.runInContext('window.monitorWarnings = {setSpecific: entries => recordWarnings(entries)}', app.context);
  app.context.recordWarnings = entries => feed.push(Array.from(entries, entry => structuredClone(entry)));
  app.state.sources[0].complete = false;
  const displayed = {label:['当前报告完成时间','Current report finished'],value:'previous'};
  app.state.sources[0].warnings = {partial:{id:'storage-partial:server'}, displayed_finished:displayed};
  await settle();
  assert.deepEqual(feed.at(-1).map(entry => entry.id), ['storage-partial:server']);

  const oldReport = app.element('report').src;
  const latest = {label:['新版报告完成时间','New report finished'],value:'latest'};
  app.state.sources[0] = {...app.state.sources[0], complete: true, revision: 'new',
    warnings:{newer:{id:'storage-newer:server',fields:[latest]}}};
  await vm.runInContext('refresh()', app.context);
  assert.deepEqual(feed.at(-1).map(entry => entry.id), ['storage-partial:server', 'storage-newer:server']);
  assert.deepEqual(feed.at(-1)[1].fields, [displayed, latest]);
  assert.equal(app.element('report').src, oldReport);

  app.element('newReport').onclick();
  assert.deepEqual(feed.at(-1), []);
  assert.notEqual(app.element('report').src, oldReport);
});

test('the displayed scan becomes stale at seven days and only the local source can rescan', async () => {
  const app = page('local');
  const finishedAt = Date.parse('2026-12-01T08:00:00-05:00');
  const deadline = finishedAt + 7 * 24 * 3600000;
  app.context.now = deadline - 1;
  app.state.snapshot = 'local.html';
  app.context.recordWarnings = entries => { app.warnings = structuredClone(entries); };
  vm.runInContext('Date.now = () => now; window.monitorWarnings = {setSpecific: recordWarnings}', app.context);
  await settle();
  function readyAt(time) {
    const view = new URL(app.element('report').src).searchParams.get('view');
    app.ready({data:{type:'learndl-storage-ready', language:'zh', view, finishedAt:time}});
  }
  readyAt(finishedAt);
  assert.equal(app.warnings.length, 0);
  app.context.now = deadline;
  await vm.runInContext('refresh()', app.context);
  assert.match(app.warnings[0].title[0], /7 天/);
  assert.match(app.warnings[0].title[1], /7 days/);
  const solution = app.warnings[0].solutions[0];
  assert.equal(solution.operation, 'rescan_storage');
  assert.equal(solution.target, finishedAt);
  const run = () => vm.runInContext('storage.rescanReport(' + finishedAt + ')', app.context);
  app.element('emailAfter').checked = false;
  await Promise.all([run(), run()]);
  const scans = () => app.requests.filter(request => request.url === 'storage/scan');
  assert.equal(scans().length, 1);
  assert.equal(scans()[0].body.email, false);
  assert.equal(app.element('activity').open, true);

  app.state.busy = true;
  await vm.runInContext('refresh()', app.context);
  assert.equal(app.warnings[0].solutions.length, 0);
  await run();
  app.state.busy = false;
  app.state.revision++;
  await vm.runInContext('refresh()', app.context);
  readyAt(deadline);
  assert.equal(app.warnings.length, 0);
  await run();

  app.select('remote:server');
  readyAt(finishedAt);
  assert.equal(app.warnings[0].id, 'storage-age:remote:server');
  assert.equal(app.warnings[0].solutions.length, 0);
  await run();
  assert.equal(scans().length, 1);
});
