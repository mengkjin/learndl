/* Model selection, request state and result charts for Project Archive. */
function mountModelCompare(root, {token, language, state, guest}) {
  root.classList.add('compare-page');
  const abort = new AbortController();
  const selection = new Map(state.compareSelection || []);
  const controls = state.compareControls || {};
  let result = state.compareResult, signature = state.compareSignature;
  let lang = language, pending = false, exporting = false, error = '';
  const tr = (zh, en) => lang === 'en' ? en : zh;
  const details = root.querySelector('#detail');
  details.removeAttribute('aria-live');
  details.classList.add('compare-controls');
  const output = document.createElement('div');
  output.className = 'compare-output';
  root.append(output);
  const metricNames = {
    ic_mean:['平均 IC','Mean IC'], ic_positive_rate:['IC 胜率','Positive IC share'],
    top_pf_annualized:['组合年化收益','Annualized portfolio return'], top_excess_annualized:['年化超额','Annualized excess return'],
    top_ir:['信息比率','Information ratio'], top_excess_mdd:['超额最大回撤','Maximum excess drawdown'],
    n:['样本数','Samples'], epochs:['平均训练轮数','Mean epochs'], best_epoch:['平均最优轮次','Mean best epoch'], minutes:['平均训练耗时（分钟）','Mean training time (min)'],
  };
  const labels = key => metricNames[key] ? tr(...metricNames[key]) : key;
  const percent = key => /^(top_(?!ir)|ic_positive_rate|cum_pf|cum_excess)/.test(key);
  const format = (value, key = '') => typeof value !== 'number' ? value ?? '—' :
    percent(key) ? (value * 100).toFixed(2) + '%' : Number.isInteger(value) ? String(value) : Number(value.toPrecision(5)).toString();
  const colors = ['#61d5c1','#80abff','#ffd17c','#eb93c5','#bd9cff','#a9d675','#ff947e','#88cbdc'];
  const node = (tag, text = '') => {
    const element = document.createElement(tag);
    element.textContent = text;
    return element;
  };
  const button = (text, action) => {
    const element = node('button', text);
    element.type = 'button';
    element.onclick = action;
    return element;
  };
  const modelKey = row => JSON.stringify([row.id, row.build]);
  function add(id, version) {
    const row = {id, build:version.build, name:version.name, host:version.host};
    selection.set(modelKey(row), row);
    renderSelection();
  }
  const catalog = mountArtifactLibrary(root, {token, language, state, layout:'below',
    prefix:'/api/model/compare/', comparison:{add}});
  const list = node('div');
  list.className = 'compare-selection';
  list.ondragover = event => {
    if (event.dataTransfer.types.includes('application/x-learndl-build')) event.preventDefault();
  };
  list.ondrop = event => {
    if (!event.dataTransfer.types.includes('application/x-learndl-build')) return;
    event.preventDefault();
    try {
      const item = JSON.parse(event.dataTransfer.getData('application/x-learndl-build'));
      if (['id','build','name','host'].every(key => typeof item[key] === 'string')) add(item.id, item);
    } catch { /* Ignore an invalid drag. */ }
  };
  const title = node('h2'), fields = node('div'), advanced = node('details'), advancedTitle = node('summary');
  const notice = node('p'), summaryButton = button('', calculate);
  notice.className = 'compare-notice';
  notice.setAttribute('role', 'status');
  fields.className = 'compare-fields';
  advanced.append(advancedTitle);
  details.append(title, list, fields, advanced, summaryButton, notice);
  const form = [
    ['start','开始日期','Start date','date',''], ['end','结束日期','End date','date',''],
    ['submodel','子模型','Submodel','text','best'], ['ic_benchmark','IC 基准','IC benchmark','text','market'],
    ['top_sheet','组合工作表','Portfolio worksheet','text','t50@perf_curve'],
    ['top_strategy','组合策略','Portfolio strategy','text','Top_50'],
    ['top_benchmark','组合基准','Portfolio benchmark','text','univ'],
    ['top_suffix','结果后缀','Result suffix','text','lag0'], ['top_n','选股数','Stock count','number','50'],
    ['rolling_window','滚动窗口','Rolling window','number','20'], ['corr_method','相关性','Correlation','select','pearson'],
    ['periods','分期','Periods','text','all,year,recent_year'],
    ['custom_periods','自定义分期 JSON','Custom periods JSON','text','{}'],
  ];
  if (!guest) form.push(['extra','其他报告或模型目录，每行一个','Other report or model paths, one per line','textarea','']);
  const formLabels = [];
  for (const [key, zh, en, type, initial] of form) {
    const label = node('label'), caption = node('span'), input = node(['select','textarea'].includes(type) ? type : 'input');
    formLabels.push([caption, zh, en]);
    if (type === 'select') input.append(new Option('Pearson','pearson'), new Option('Spearman','spearman'));
    if (input.tagName === 'INPUT') input.type = type;
    input.value = controls[key] ?? initial;
    controls[key] = input.value;
    input.oninput = () => { controls[key] = input.value; updateStatus(); };
    label.append(caption, input);
    (key === 'start' || key === 'end' ? fields : advanced).append(label);
  }
  function currentSignature() {
    return JSON.stringify([[...selection.keys()], controls]);
  }
  function updateStatus() {
    notice.textContent = error || (pending ? tr('正在读取并比较已有结果…','Comparing saved results…') :
      result && currentSignature() !== signature ? tr('选择已改变，下方仍展示上次结果。','Selection changed. Results below are from the previous comparison.') : '');
    const extraCount = guest ? 0 : controls.extra.split('\n').filter(line=>line.trim()).length;
    summaryButton.disabled = pending || selection.size + extraCount < 2;
    for (const el of output.querySelectorAll('[data-export]')) el.disabled = pending || exporting || currentSignature() !== signature;
  }
  function renderSelection() {
    const items = [];
    for (const [id, model] of selection) {
      const entry = node('div'), remove = button('×', () => { selection.delete(id); renderSelection(); });
      entry.append(node('strong',model.name), node('small',[model.host,model.build].filter(Boolean).join(' · ')), remove);
      remove.setAttribute('aria-label', tr('移除','Remove') + ' ' + model.name + ' ' + model.build);
      items.push(entry);
    }
    list.replaceChildren(...(items.length ? items : [node('p',tr('点击 ＋ 或拖入模型版本','Use ＋ or drag model builds here'))]));
    updateStatus();
  }
  async function request(body) {
    const response = await fetch('/api/model/compare/action', {method:'POST', signal:abort.signal,
      headers:{Authorization:'Bearer '+(typeof token === 'function' ? token() : token),'Content-Type':'application/json'}, body:JSON.stringify(body)});
    if (!response.ok) throw Error((await response.json().catch(()=>null))?.error || 'HTTP '+response.status);
    return response;
  }
  async function calculate() {
    pending = true; error = '';
    const revision = currentSignature();
    updateStatus();
    try {
      const {extra, ...parameters} = controls;
      for (const key of ['start','end']) parameters[key] = parameters[key] ? Number(parameters[key].replaceAll('-','')) : null;
      for (const key of ['top_n','rolling_window']) parameters[key] = Number(parameters[key]);
      parameters.periods = parameters.periods.split(',').map(value => value.trim()).filter(Boolean);
      parameters.custom_periods = JSON.parse(parameters.custom_periods);
      result = await (await request({action:'compare', parameters, models:[...selection.values()],
        extra:guest ? [] : extra.split('\n').map(line=>line.trim()).filter(Boolean)})).json();
      signature = revision;
      renderResult();
    } catch (failure) { error = failure.message; }
    finally { pending = false; updateStatus(); }
  }
  async function exportReport(format_) {
    exporting = true; error = '';
    updateStatus();
    try {
      const response = await request({action:'export', id:result.id, format:format_});
      const url = URL.createObjectURL(await response.blob());
      const link = node('a'); link.href = url; link.download = 'comparison.'+format_; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 30_000);
    } catch (failure) { error = failure.message; }
    finally { exporting = false; updateStatus(); }
  }
  function table(rows, columns = Object.keys(rows[0] || {})) {
    const box = node('div'), grid = node('table');
    box.className = 'compare-table';
    const heading = grid.createTHead().insertRow();
    heading.append(...columns.map(key => node('th', key === 'model' ? tr('模型','Model') : labels(key))));
    const body = grid.createTBody();
    for (const row of rows) {
      const line = body.insertRow();
      for (const key of columns) line.insertCell().textContent = format(row[key], key);
    }
    box.append(grid);
    return box;
  }
  function seriesChart(section, rows, key, palette) {
    chartObservers.get(section)?.disconnect();
    chartObservers.delete(section);
    section.querySelector('.compare-chart')?.remove();
    const panel = node('figure'), canvas = node('canvas'), legend = node('figcaption'), tooltip = node('div');
    panel.className = 'compare-chart'; tooltip.className = 'compare-tooltip'; tooltip.hidden = true;
    canvas.setAttribute('aria-label', section.querySelector('h2').textContent);
    canvas.setAttribute('role','img');
    panel.append(canvas, legend, tooltip); section.append(panel);
    const groups = new Map(), dates = new Map();
    for (const row of rows) {
      if (!groups.has(row.model)) groups.set(row.model, []);
      groups.get(row.model).push(row);
      if (!dates.has(row.date)) dates.set(row.date, []);
      dates.get(row.date).push(row);
    }
    for (const name of groups.keys()) {
      const entry = node('span', name); entry.style.borderColor = palette.get(name); legend.append(entry);
    }
    const allDates = [...dates.keys()].sort((a,b)=>a-b);
    const finite = rows.map(row=>row[key]).filter(Number.isFinite);
    if (!finite.length) { canvas.replaceWith(node('p',tr('没有可绘制的数据。','No values to plot.'))); return; }
    const toTime = date => Date.UTC(Math.floor(date/10000),Math.floor(date/100)%100-1,date%100);
    const first = toTime(allDates[0]), last = toTime(allDates.at(-1));
    const min = Math.min(0,...finite), max = Math.max(0,...finite);
    let coordinates = [];
    function draw() {
      const width = canvas.clientWidth, height = canvas.clientHeight;
      if (width < 100) return;
      const ratio = devicePixelRatio || 1;
      canvas.width = width * ratio; canvas.height = height * ratio;
      const ctx = canvas.getContext('2d');
      ctx.scale(ratio,ratio);
      const left = 67, right = width-16, bottom = height-25, top = 12;
      const x = date => left + (0.04 + 0.96 * (toTime(date)-first)/(last-first || 1)) * (right-left);
      const y = value => bottom - (value-min)/(max-min || 1)*(bottom-top);
      ctx.font = '11px system-ui'; ctx.fillStyle = '#a6b8cc'; ctx.strokeStyle = '#344355';
      for (let i=0; i<=4; i++) {
        const value = min+(max-min)*i/4, line = y(value);
        ctx.beginPath(); ctx.moveTo(left,line); ctx.lineTo(right,line); ctx.stroke();
        ctx.fillText(format(value,key),4,line+4);
      }
      ctx.fillText(String(allDates[0]), left, height-5);
      if (last !== first) ctx.fillText(String(allDates.at(-1)), right-50, height-5);
      coordinates = allDates.map(date=>[date,x(date)]);
      for (const [name, values] of groups) {
        ctx.strokeStyle = ctx.fillStyle = palette.get(name); ctx.lineWidth = 2;
        ctx.beginPath();
        let previous = false;
        if (key === 'cum_ic' || !values[0].path_gap) { ctx.moveTo(left,y(0)); previous = true; }
        for (const row of values) {
          if (!Number.isFinite(row[key])) { previous = false; continue; }
          const xx = x(row.date), yy = y(row[key]);
          if (!previous || row.path_gap) {
            ctx.moveTo(xx,yy); ctx.fillRect(xx-1,yy-1,3,3);
          } else ctx.lineTo(xx,yy);
          previous = true;
        }
        ctx.stroke();
      }
    }
    const observer = new ResizeObserver(() => requestAnimationFrame(draw));
    observer.observe(canvas);
    chartObservers.set(section,observer);
    canvas.onpointermove = event => {
      if (!coordinates.length) return;
      const [date] = coordinates.reduce((best,row)=>Math.abs(row[1]-event.offsetX)<Math.abs(best[1]-event.offsetX)?row:best);
      const entries = dates.get(date).map(row=>node('div',row.model+' · '+format(row[key],key)+
        (key==='cum_ic' ? ' · IC '+format(row.ic) : '')));
      tooltip.replaceChildren(node('strong',String(date)),...entries); tooltip.hidden = false;
      tooltip.style.left = Math.max(0,Math.min(event.offsetX,panel.clientWidth-tooltip.offsetWidth))+'px';
    };
    canvas.onpointerleave = () => { tooltip.hidden = true; };
  }
  function bars(parent, rows, key, palette) {
    parent.replaceChildren();
    const values = rows.filter(row => Number.isFinite(row[key]));
    const bound = Math.max(...values.map(row=>Math.abs(row[key])), 0.000001);
    for (const row of values) {
      const line = node('div'), track = node('div'), bar = node('i'), value = node('span',format(row[key],key));
      line.className = 'compare-bar-row'; track.className = 'compare-bar-track';
      bar.style.width = Math.abs(row[key]) / bound * 50 + '%';
      bar.style.backgroundColor = palette.get(row.model);
      if (row[key] < 0) bar.className = 'negative';
      track.append(bar); line.append(node('span',row.model),track,value); parent.append(line);
    }
  }
  const chartObservers = new Map();
  function clearChartObservers() {
    chartObservers.forEach(observer=>observer.disconnect());
    chartObservers.clear();
  }
  function renderResult() {
    clearChartObservers();
    output.replaceChildren();
    if (!result) return;
    const palette = new Map(result.summary.map((row,index)=>[row.model,colors[index%colors.length]]));
    const section = title => {
      const panel = node('section'); panel.className = 'panel'; panel.append(node('h2',title)); output.append(panel); return panel;
    };
    for (const kind of ['ic','top']) {
      const panel = section(kind==='ic'?tr('累计 IC','Cumulative IC'):tr('Top50 累计走势','Top50 cumulative returns'));
      const heading = panel.querySelector('h2');
      if (kind === 'top' && result.top_n !== 50) heading.textContent = 'Top'+result.top_n+(lang==='en'?' cumulative returns':' 累计走势');
      const window = result.windows[kind];
      if (!window) {
        const reason = result.diagnostics.find(row=>row.template===kind && !row.model)?.reason;
        panel.append(node('p',reason?.startsWith('No common') ? tr('所选范围内没有共同日期。','No common dates in the selected range.') :
          tr('可比较的数据不足两个模型。','Fewer than two models have comparable data.')));
        continue;
      }
      panel.append(node('small',window.start+' – '+window.end+' · '+window.n_dates+tr(' 个观察值 · ',' observations · ')+window.n_models+'/'+result.summary.length+tr(' 个模型',' models')));
      if (kind==='top') {
        const select = node('select');
        select.setAttribute('aria-label',tr('收益口径','Return measure'));
        select.append(new Option(tr('组合收益','Portfolio return'),'cum_pf'),new Option(tr('累计超额','Cumulative excess'),'cum_excess'));
        select.value = state.compareTop || 'cum_pf';
        panel.append(select);
        select.onchange = () => {
          state.compareTop = select.value;
          seriesChart(panel,result.curves.top,select.value,palette);
        };
        select.onchange();
      } else seriesChart(panel,result.curves.ic,'cum_ic',palette);
    }
    const metrics = section(tr('关键指标','Key metrics')), selector = node('select'), plot = node('div');
    const keys = Object.keys(metricNames).filter(key=>result.summary.some(row=>Number.isFinite(row[key])));
    if (keys.length) {
      selector.setAttribute('aria-label',tr('关键指标','Key metric'));
      selector.append(...keys.map(key=>new Option(labels(key),key)));
      selector.value = keys.includes(state.compareMetric) ? state.compareMetric : keys[0];
      selector.onchange = () => { state.compareMetric = selector.value; bars(plot,result.summary,selector.value,palette); };
      metrics.append(selector,plot,table(result.summary,['model',...keys]));
      selector.onchange();
    } else metrics.append(node('p',tr('当前对比没有可用指标。','No metrics for this comparison.')));
    if (result.training.length) {
      const training = section(tr('训练程度（整个版本）','Training extent (full build)'));
      for (const key of ['epochs','best_epoch','minutes']) {
        const rows = result.training.filter(row=>row[key]).map(row=>({model:row.model,[key]:row[key].mean,n:row[key].n}));
        if (!rows.length) continue;
        const chart = node('div');
        bars(chart,rows,key,palette);
        training.append(node('h3',labels(key)),chart,table(rows,['model',key,'n']));
      }
    }
    const more = node('details'); more.className = 'panel compare-more';
    more.append(node('summary',tr('分期、相关性及诊断','Periods, correlations and diagnostics')));
    for (const [label, entries] of [[tr('分期指标','Period metrics'),result.periods],
      [tr('相关性及样本数','Correlations and sample counts'),result.correlations]]) {
      const group = node('details'); group.append(node('summary',label));
      for (const [key, rows] of Object.entries(entries)) {
        const part = node('details'); part.append(node('summary',key),table(rows)); group.append(part);
      }
      more.append(group);
    }
    if (result.diagnostics.length) more.append(table(result.diagnostics,['template','model','period','date','reason']));
    const methodology = node('ul');
    for (const text of Object.values(result.methodology)) methodology.append(node('li',text));
    more.append(methodology);
    output.append(more);
    const downloads = node('div');
    downloads.className = 'row';
    for (const [format_, label] of [['xlsx','Excel'], ['pdf','PDF']]) {
      const download = button(tr('导出 ','Export ')+label,()=>exportReport(format_));
      download.dataset.export = '';
      downloads.append(download);
    }
    output.append(downloads);
    updateStatus();
  }
  function display(next) {
    lang = next;
    catalog.display(lang,'below');
    title.textContent = tr('对比清单','Comparison list');
    summaryButton.textContent = tr('开始对比','Compare');
    advancedTitle.textContent = tr('高级设置','Advanced settings');
    for (const [label,zh,en] of formLabels) label.textContent = tr(zh,en);
    renderSelection(); renderResult();
  }
  display(lang);
  return {
    display, load:catalog.load,
    save() {
      catalog.save();
      Object.assign(state,{compareSelection:[...selection],compareControls:controls,compareResult:result,compareSignature:signature});
    },
    dispose() { abort.abort(); catalog.dispose(); clearChartObservers(); },
  };
}
