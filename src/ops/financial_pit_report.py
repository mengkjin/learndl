"""Render the frozen PIT scan for local review and queue its original evidence once."""
from __future__ import annotations

import csv
import gzip
import io
import json
from collections import Counter
from hashlib import sha256
from html import escape
from pathlib import Path

from src.ops.financial_pit_types import Issue, Report
from src.shared.file_ops import atomic_bytes

__all__ = ['render_scan', 'deliver_scan']


def _summary(report: Report) -> tuple[str, str]:
    failed = len(report['errors'])
    checked, total = report['checked'], report['partitions']
    blocked = [row for row in report['issues'] if row['blocking']]
    status = '检查未完成' if failed or not total or checked != total else ('待核实' if blocked else '通过')
    text = (f"截至 {report['through']}，已检查 {checked}/{total} 个分区，记录 {failed} 项检查错误。"
            f"需处理 {len(blocked)} 个区间，涉及 {len({row['secid'] for row in blocked})} 个证券代码。")
    return status, text


def _csv(issues: list[Issue]) -> bytes:
    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(('table', 'secid', 'period', 'from', 'through', 'kind', 'blocking', 'modes', 'fields', 'candidates'))
    for row in issues:
        values = [row['table'], f"{row['secid']:06}", row['period'], row['from'], row['through'], row['kind'],
                  row['blocking'], '|'.join(row['modes']), '|'.join(row['fields']), '|'.join(row['candidates'])]
        # Do not let a vendor column name execute as a spreadsheet formula.
        writer.writerow("'" + value if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@'))
                        else value for value in values)
    return output.getvalue().encode('utf-8-sig')


def _bars(counts: Counter[str]) -> str:
    if not counts:
        return '<small>无待处理项</small>'
    maximum = max(counts.values())
    return ''.join(f'<div class="bar"><span>{escape(name)}</span><meter min="0" max="{maximum}" '
                   f'value="{count}"></meter><b>{count}</b></div>' for name, count in counts.most_common())


_PAGE = """
<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>财务 PIT 全历史预检</title>
<style>
*{box-sizing:border-box}body{background:#f4f6f8;color:#163548;font:15px/1.65 system-ui,sans-serif;
margin:2rem auto;padding:0 1rem;max-width:1140px;overflow-wrap:anywhere}
h1{font-size:clamp(22px,4vw,31px);margin:.3rem 0}h2{font-size:17px;margin:0 0 .8rem}
small{color:#476275}summary{cursor:pointer;color:#005e62}section{background:white;padding:1rem;margin:1rem 0;border-radius:10px}
.grid{display:grid;gap:1rem;grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr))}
.bar{display:grid;grid-template-columns:40% 1fr 17%;gap:6px;align-items:center;margin:5px 0;font-size:13px}
meter{width:100%;height:18px}b{text-align:right}.scroll{overflow:auto}table{font-size:13px;border-collapse:collapse;
width:100%;text-align:left;min-width:950px}td,th{padding:8px;border-bottom:1px solid #dce4e9;max-width:23em}
details[open]{min-width:16em}details p{white-space:pre-wrap}
th{background:#eaf3f2}input,button{padding:7px;margin:5px 0;max-width:100%;font:inherit;
border:1px solid #b5c7cd;border-radius:5px;background:#fff}button:enabled{cursor:pointer;color:#005e62}
</style><main>
"""

_DETAIL = """
<section><h2>区间明细</h2>
<input id="query" type="search" placeholder="搜索代码、报告期、字段" aria-label="搜索区间">
<label><input type="checkbox" id="only"> 只看待处理</label>
<div class="scroll"><table><thead><tr><th>状态</th><th>表</th><th>证券</th><th>报告期</th>
<th>起止日</th><th>原因</th><th>口径</th><th>差异字段</th><th>候选差异</th></tr></thead><tbody></tbody></table></div>
<button id="prev">上一页</button> <span id="step" aria-live="polite"></span> <button id="next">下一页</button>
</section></main>
<script>
const rows=JSON.parse(document.querySelector('#data').textContent), size=50,
      query=document.querySelector('#query'), only=document.querySelector('#only'),
      prev=document.querySelector('#prev'), next=document.querySelector('#next');
let start=0, subset=rows;
function show(){
  const body=document.querySelector('tbody');
  body.replaceChildren();
  for(const row of subset.slice(start,start+size)){
    const tr=body.insertRow();
    for(const value of row.slice(0,-1)) tr.insertCell().textContent=value;
    const cell=tr.insertCell(), evidence=row.at(-1);
    if(evidence.length){
      const details=document.createElement('details');
      details.appendChild(document.createElement('summary')).textContent=evidence.length+' 条';
      for(const text of evidence) details.appendChild(document.createElement('p')).textContent=text;
      cell.appendChild(details);
    } else cell.textContent='—';
  }
  document.querySelector('#step').textContent=(subset.length?start+1:0)+'–'+Math.min(start+size,subset.length)+' / '+subset.length;
  prev.disabled=start===0;
  next.disabled=start+size>=subset.length;
}
function filter(){
  const q=query.value.trim().toLowerCase();
  subset=rows.filter(row=>(!only.checked || row[0]==='待处理') && row.join(' ').toLowerCase().includes(q));
  start=0;
  show();
}
query.oninput=only.onchange=filter;
prev.onclick=()=>{start-=size;show()};
next.onclick=()=>{start+=size;show()};
show();
</script></html>
"""


def _evidence(issue: Issue) -> list[str]:
    names = ['ts_code', '_vendor_day', 'available_date', *issue['fields']]
    return ['\n'.join(f"{name} = {row.get(name) if row.get(name) is not None else '空'}" for name in names)
            for row in issue['rows']]


def _coverage(report: Report) -> str:
    coverage = report.get('coverage', {})
    dates = [day for periods in coverage.values() for day in periods]
    if not dates:
        return ''
    calendar = {year * 10000 + quarter for year in range(min(dates) // 10000, max(dates) // 10000 + 1)
                for quarter in (331, 630, 930, 1231)}
    records = []
    for name, periods in sorted(coverage.items()):
        if not periods:
            records.append(f'<li>{escape(name)} 无分区</li>')
            continue
        gaps = sorted(d for d in calendar.difference(periods) if min(periods) < d <= max(dates))
        detail = '、'.join(map(str, gaps)) or '无'
        records.append(f'<li>{escape(name)} · {len(periods)} 期 · {min(periods)}–{max(periods)} · 期间缺季 {escape(detail)}</li>')
    return ('<section><h2>冻结文件覆盖范围</h2><ul>' + ''.join(records)
            + '</ul><small>仅核查目录已有分区。各表首期可能不同，缺季需另核对当时披露要求。</small></section>')


def _html(report: Report, status: str, summary: str) -> bytes:
    pending = [r for r in report['issues'] if r['blocking']]
    groups = [('按财务表', Counter(r['table'] for r in pending)), ('按报告年度', Counter(str(r['period'])[:4] for r in pending)),
              ('按原因', Counter(r['kind'] for r in pending))]
    charts = ''.join(f'<div><h2>{label}</h2>{_bars(counts)}</div>' for label, counts in groups)
    errors = ''.join(f"<li>{escape(e['table'])} · {escape(str(e['period']))} · {escape(e['error'])}</li>"
                     for e in report['errors'])
    details = [['待处理' if r['blocking'] else '记录', r['table'], f"{r['secid']:06}", r['period'],
                f"{r['from']}–{r['through']}", r['kind'], ' / '.join(r['modes']), ', '.join(r['fields']), _evidence(r)]
               for r in report['issues']]
    data = json.dumps(details, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    page = (_PAGE + f'<small>Learndl · 持续维护</small><h1>财务 PIT 全历史预检 · {escape(status)}</h1>'
            f'<p>{escape(summary)}</p><small>输入标识 {escape(report["identity"])}</small>'
            + (f'<section><h2>检查错误</h2><ul>{errors}</ul></section>' if errors else '')
            + f'<section class="grid">{charts}</section>' + _coverage(report)
            + '<small>图表统计待处理区间。同一证券可涉及多个报告期或多个区间。候选原行和完整证据见压缩明细。</small>'
            f'<script type="application/json" id="data">{data}</script>' + _DETAIL)
    return page.encode()


def _render(root: Path, raw: bytes) -> tuple[list[Path], str, str]:
    report: Report = json.loads(raw)
    status, summary = _summary(report)
    files = [root / name for name in ('financial-pit-report.html', 'financial-pit-issues.csv', 'financial-pit-report.json.gz')]
    atomic_bytes(files[0], _html(report, status, summary))
    atomic_bytes(files[1], _csv(report['issues']))
    atomic_bytes(files[2], gzip.compress(raw, compresslevel=6, mtime=0))
    return files, status, summary


def render_scan(root: Path) -> list[Path]:
    """Export an offline summary, interval ledger and exact compressed scan, without sending."""
    return _render(root, (root / 'report.json').read_bytes())[0]


def deliver_scan(root: Path) -> None:
    """Queue each distinct report once. Retry the same bytes after a failed queue handoff."""
    from src.ops.scheduling.data_maintenance import TASK
    from src.proj.util.web.emailer import Email

    raw = (root / 'report.json').read_bytes()
    identity = 'financial-pit-scan:' + sha256(raw).hexdigest()
    files, status, summary = _render(root, raw)
    body = (f'{summary}\n\n请打开 HTML 查阅区间分布，CSV 列出逐项差异。'
            f'完整候选原行和检查日志见 JSON 压缩文件。\n\n报告标识 {identity}')
    if not Email.enqueue_once(f'财务 PIT 全历史预检 · {status}', body, delivery_id=identity, attachments=files, task=TASK):
        raise OSError(f'Could not persist PIT scan notification {identity}')
