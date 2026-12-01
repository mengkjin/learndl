const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const html = fs.readFileSync(path.join(__dirname, '../src/api/learndl_monitor/storage.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function page(remembered = '', search = '') {
  const elements = new Map();
  const requests = [];
  const state = {
    busy: false, error: '', snapshot: '', progress: [], revision: 0, local_host: 'laptop',
    sources: [{ id: 'server', source_host: 'server', finished: '2026-11-23T10:00:00+00:00', complete: true, revision: 'first' }],
  };
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      hidden: false, textContent: '', parentElement: {},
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
    localStorage: { getItem: key => values.get(key), setItem: (key, value) => values.set(key, value) },
    setInterval() {}, confirm: () => true, URL, URLSearchParams,
    setTimeout(callback) { timers.set(++timerId, callback); return timerId; },
    clearTimeout(id) { timers.delete(id); },
    window: { location: new URL('http://127.0.0.1:8503/test' + search),
      addEventListener(name, callback) { listeners.set(name, callback); } },
    history: { replaceState() {} },
    fetch: async (url, options) => {
      requests.push({ url, options });
      return { ok: true, json: async () => structuredClone(state) };
    },
  });
  context.location = context.window.location;
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../src/api/learndl_monitor/navigation.js'), 'utf8'), context);
  vm.runInContext(script, context);
  function select(source) {
    element('source').value = source;
    element('source').onchange();
  }
  function ready(overrides = {}) {
    const report = element('report');
    const params = new URL(report.src, context.location).searchParams;
    listeners.get('message')({
      source: report.contentWindow, origin: report.sandbox ? 'null' : context.location.origin,
      data: {type: 'learndl-storage-ready', view: params.get('view'), language: params.get('lang')},
      ...overrides,
    });
  }
  return { state, element, context, requests, messages, values, select, ready, timers };
}

const settle = () => new Promise(resolve => setImmediate(resolve));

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
  app.element('language').onchange({target: {value: 'zh'}});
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
  app.element('language').onchange({target: {value: 'en'}});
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
