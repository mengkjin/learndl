"""Render portable TOP50 comparisons with matching trajectories and tables."""
from __future__ import annotations

__all__ = ['render']

import json
from pathlib import Path

import numpy as np


def render(directory: Path, summary: dict, trajectories: dict) -> None:
    """Write a single HTML report with embedded data and a static summary figure."""
    names = {'intersection': 'T50 交集池', 'legacy': '原 RL 实验池', 'single': 'P0 单笔', 'multi': 'P0 多笔',
             'tilt': 'P1 调权', 'rule': '5% 暂缓规则', 'fixed': '固定反向动量'}
    data = {}
    csv_rows = []
    for key, metrics in summary['results'].items():
        parts = key.split('/')
        if len(parts) == 4:
            src, pool, bp, arm = parts
            account = key
        else:
            pool, bp, arm = parts
            src, account = pool, key
        ref = trajectories[f'{pool}/{bp}/robust']
        rows = trajectories[account]
        data[key] = dict(name=names[arm], train=names[src], pool=names[pool], bp=bp,
                         dates=[r['date'] for r in rows], delta=metrics['delta_pp'],
                         strategy=[r['nav'] - 1 for r in rows], control=[r['nav'] - 1 for r in ref],
                         relative=[r['nav'] / b['nav'] - 1 for r, b in zip(rows, ref, strict=True)],
                         metrics=metrics)
        csv_rows.extend((key, r['date'], r['period_return'], r['turnover'], r['cost'],
                         json.dumps(r['swaps'], separators=(',', ':'))) for r in rows)
    embedded = json.dumps(dict(series=data, gates=summary['gates'], holdout=summary['holdout'],
                               selection=summary['selection'], quality=summary['data'], rows=csv_rows),
                          ensure_ascii=False, allow_nan=False).replace('<', '\\u003c')
    output = directory / 'report.html'
    temporary = output.with_suffix('.tmp')
    temporary.write_text(_HTML.replace('@@DATA@@', embedded), encoding='utf-8')
    temporary.replace(output)
    _figure(directory, summary)


def _figure(directory: Path, summary: dict) -> None:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    arms = ('single', 'multi', 'tilt')
    values = [summary['results'][f'intersection/intersection/6.5/{a}'] for a in arms]
    fig = Figure(figsize=(8.6, 3.6), layout='constrained', facecolor='#f7f9fb')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_facecolor('#f7f9fb')
    names = ('Single deferral', 'Multiple deferrals', 'Active weighting')
    changes = np.asarray([v['delta_pp'] for v in values])
    ax.barh(names, changes, color=['#12706b' if x >= 0 else '#af532f' for x in changes], height=.44)
    ax.invert_yaxis()
    ax.axvline(0, color='#54717b', linewidth=1)
    ax.set_xlabel('Cumulative net return vs robust TOP50 (percentage points)')
    ax.set_title('T50 intersection  |  6.5 bp per amount traded', loc='left', color='#173844')
    ax.grid(True, axis='x', alpha=.18)
    ax.margins(x=.25)
    for y, value in enumerate(changes):
        ax.annotate(f'{value:+.2f}', (value, y), xytext=(7 if value >= 0 else -7, 0), textcoords='offset points',
                    ha='left' if value >= 0 else 'right', va='center', weight='bold')
    for border in ax.spines.values():
        border.set_visible(False)
    fig.savefig(directory / 'primary.png', dpi=150)


_HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TOP50 换股与主动调权</title>
<style>
:root{color:#183744;background:#f3f7f7;font:16px/1.6 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:40px 24px}header{max-width:820px;margin-bottom:24px}
h1{font-size:clamp(32px,5vw,52px);line-height:1.1;margin:0}h2{font-size:22px;margin:0 0 12px}
section{background:white;border:1px solid #d8e4e4;border-radius:12px;padding:20px;margin:14px 0}
p{margin:8px 0}small{color:#476570}.controls{display:flex;gap:12px;flex-wrap:wrap}
select,button{font:inherit;background:#f5faf9;border:1px solid #b7cfce;border-radius:6px;padding:5px 9px;color:#193942}
button{cursor:pointer}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #dee8e8;text-align:right;padding:8px 7px;white-space:nowrap}
th:first-child,td:first-child{text-align:left}.scroll{overflow:auto}canvas{width:100%;height:290px;display:block}.controls label{min-width:0}.controls select{max-width:100%;min-width:0}
summary{cursor:pointer}pre{overflow:auto;font-size:13px;max-height:360px}.tag{font-weight:700;color:#006c63}
@media(max-width:550px){main{padding:20px 10px}section{padding:12px}canvas{height:230px}.controls>*{max-width:100%}.controls select{display:block;max-width:min(315px,calc(100vw - 46px))}}
</style>
<main><header><small>量化研究 · TOP50</small><h1>换股与主动调权</h1>
<p>双池各自训练，以 T50 交集池的本池测试为主。换股、调权和 robust 使用同一组结算日期。</p></header>
<section><h2>主要对照</h2><div id="headline" class="scroll"></div><p id="gate"></p></section>
<section><h2>逐日相对净值</h2><div class="controls"><label>账户 <select id="account"></select></label>
<button id="export">导出该账户 CSV</button></div><p id="reading" class="tag"></p>
<canvas id="trajectory" role="img" aria-label="相对基准净值走势"></canvas><p id="period"></p><details><summary>分季度收益</summary><div id="quarterly" class="scroll"></div></details></section>
<section><h2>同池与跨池</h2><div id="matrix" class="scroll"></div></section>
<section><h2>2026 年留出验证</h2><p id="holdout"></p><div id="holdout-table" class="scroll"></div></section>
<section><details><summary>数据覆盖与训练选择</summary><pre id="details"></pre></details></section>
</main>
<script>
const D=@@DATA@@;
const el=id=>document.getElementById(id);
const fmt=(n,d=2)=>Number(n).toFixed(d);
const pp=n=>(n>0?'+':'')+fmt(n);
const pct=n=>fmt(100*n)+'%';
function table(host,head,rows){
  const t=document.createElement('table'),h=t.createTHead().insertRow();
  for(const value of head){const cell=document.createElement('th');cell.scope='col';cell.textContent=value;h.append(cell)}
  const body=t.createTBody();
  for(const row of rows){const tr=body.insertRow();for(const value of row)tr.insertCell().textContent=value}
  el(host).replaceChildren(t);
}
const main=Object.entries(D.series).filter(([k])=>k.startsWith('intersection/intersection/6.5/'));
const gateFields={net_gain:'累计收益',positive_years:'领先年份',turnover:'换手',drawdown:'回撤',cost_stress:'成本压力'};
table('headline',['方案','累计净收益','基准','差（百分点）','日均双边换手','最大回撤','未达到的条件'],
  main.map(([key,v])=>{const g=D.gates[key.split('/').at(-1)],m=v.metrics;
    return [v.name,pct(m.own.net),pct(m.reference.net),pp(v.delta),pct(m.own.turnover),pct(m.own.drawdown),
    Object.entries(g.checks).filter(([,pass])=>!pass).map(([k])=>gateFields[k]).join('、')||'—']}));
el('gate').textContent=Object.values(D.gates)[0].full_development?
  '完整开发期 · '+Object.values(D.gates).filter(g=>g.passed).length+' 个方案通过全部门槛':
  '本机开发期。三年门槛暂未用于准入。';
table('matrix',['训练池','测试池','成本（bp）','方案','差（百分点）','相对固定规则','相对净值 95% 区间'],
  Object.values(D.series).map(v=>{const m=v.metrics,ci=m.paired.at(-1).relative_nav_ci95;
    return [v.train,v.pool,v.bp,v.name,pp(v.delta),m.simple_rule_delta_pp===undefined?'—':pp(m.simple_rule_delta_pp),
      ci?ci.map(pct).join(' 至 '):'—']}));
const status={development_only:'本机开发阶段',not_eligible:'没有方案通过完整开发期门槛',
  data_unavailable:'缺少可连续结算的数据',frozen_replay_completed:'已完成冻结方案回放，上游 GRU 样本外来源待核验'};
el('holdout').textContent=(status[D.holdout.status]||D.holdout.status)+(D.holdout.error?' · '+D.holdout.error:'');
if(D.holdout.results)table('holdout-table',['方案','起止结算日','净收益差（百分点）'],
  Object.entries(D.holdout.results).map(([name,v])=>[name,v.dates.join(' 至 '),pp(v.delta_pp)]));
el('details').textContent=JSON.stringify({data:D.quality,selection:D.selection},null,2);
const select=el('account'),canvas=el('trajectory');
for(const [key,v] of Object.entries(D.series))select.add(new Option(v.name+' · '+v.train+' → '+v.pool+' · '+v.bp+' bp',key));
select.value=main[0][0];
function draw(){
  const d=D.series[select.value],w=canvas.clientWidth,h=canvas.clientHeight,r=window.devicePixelRatio||1;
  canvas.width=w*r;canvas.height=h*r;
  const c=canvas.getContext('2d');c.scale(r,r);
  const l=58,t=12,b=h-28,right=w-11;
  const low=Math.min(0,...d.relative), high=Math.max(0,...d.relative),span=Math.max(high-low,0.0001);
  const y=v=>b-(v-low+span*.08)/(span*1.16)*(b-t);
  c.font='12px system-ui';c.textAlign='right';
  for(let k=0;k<5;k++){const v=low+span*k/4;c.strokeStyle='#dde8e8';c.beginPath();c.moveTo(l,y(v));c.lineTo(right,y(v));c.stroke();
    c.fillStyle='#3b5a65';c.fillText(pct(v),l-7,y(v)+4)}
  c.strokeStyle='#8aa3aa';c.beginPath();c.moveTo(l,y(0));c.lineTo(right,y(0));c.stroke();
  c.strokeStyle='#007971';c.lineWidth=2;c.beginPath();
  d.relative.forEach((value,i)=>{const x=l+(right-l)*i/Math.max(d.relative.length-1,1);if(i===0)c.moveTo(x,y(value));else c.lineTo(x,y(value))});c.stroke();
  c.textAlign='left';c.fillText(d.dates[0],l,b+18);c.textAlign='right';c.fillText(d.dates.at(-1),right,b+18);
  el('reading').textContent=d.name+' · 期末累计净收益差 '+pp(d.delta)+' 个百分点';
  el('period').textContent=d.dates.length+' 个结算日 · 期末相对净值 '+pct(d.relative.at(-1));
  table('quarterly',['季度','策略','robust','收益差（百分点）'],
    Object.entries(d.metrics.quarterly).map(([q,v])=>[q,pct(v),pct(d.metrics.reference_quarterly[q]),
      pp(100*(v-d.metrics.reference_quarterly[q]))]));
}
select.addEventListener('change',draw);window.addEventListener('resize',draw);
el('export').addEventListener('click',()=>{
  const quote=v=>'"'+String(v).replace(/"/g,'""')+'"';
  const rows=D.rows.filter(row=>row[0]===select.value);
  rows.unshift(['account','date','return','turnover','cost','swaps']);
  const url=URL.createObjectURL(new Blob([rows.map(r=>r.map(quote).join(',')).join('\\n')],{type:'text/csv'}));
  const a=document.createElement('a');a.href=url;a.download=select.value.replaceAll('/','-')+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),500);
});
draw();
</script></html>"""
