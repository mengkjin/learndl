"""Read-only allocated-space scan and standalone HTML reporting (standard library only)."""
from __future__ import annotations

__all__ = [
    'StorageNode',
    'FilesystemUsage',
    'StorageScan',
    'display_depth',
    'format_size',
    'scan_storage',
    'render_node',
    'render_html',
    'write_report',
    'generate_report',
]

import html
import json
import os
import shutil
import stat
import time
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Any

from src.shared.partition_dates import partition_date

from .storage_mounts import expected_interim, filesystem_label, linux_mounts, mount_warning


RCQUANT = ('data', 'Miscellaneous', 'Rcquant')
MINIBATCH_RUNS = ('data', 'Interim', 'MiniBatch', 'runs')
DATABLOCK = ('data', 'Interim', 'DataBlock')
DATED_TABLE_ROOTS = {'DataBase', 'Export'}
FLAT_EXPORTS = {'factor_model_port', 'trading_portfolio'}


@dataclass
class YearSummary:
    size: int = 0
    files: int = 0
    first: str = ''
    last: str = ''

    def add(self, size: int, date: str) -> None:
        self.size += size
        self.files += 1
        self.first = min(self.first or date, date)
        self.last = max(self.last, date)


@dataclass
class StorageNode:
    path: str
    size: int = 0
    own: int = 0
    complete: bool = True
    target: str | None = None
    is_dir: bool = False
    children: list[StorageNode] = field(default_factory=list)
    node_id: int = 0
    has_children: bool = False
    file_count: int | None = None
    date_start: str | None = None
    date_end: str | None = None
    years: dict[str, YearSummary] | None = None
    has_unlisted_children: bool = False
    filesystem: str | None = None


@dataclass
class FilesystemUsage:
    label: str
    total: int
    free: int
    project: int = 0


@dataclass
class StorageScan:
    root: Path
    node: StorageNode
    started: str
    finished: str
    entries: int
    disk_total: int
    disk_free: int
    errors: list[str]
    error_count: int
    report_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    filesystems: dict[int, FilesystemUsage] = field(default_factory=dict)
    interim_warning: str = ''
    interim_source: str = ''
    permission_errors: int = 0


def display_depth(parts: tuple[str, ...]) -> int:
    """Depth relative to the scan root; unknown project categories retain two levels."""
    if parts and parts[0] == 'data':
        if parts[:3] == RCQUANT:
            return 4
        if parts[:4] == MINIBATCH_RUNS or parts[:3] == DATABLOCK:
            return 5
        if len(parts) >= 5 and parts[1] in DATED_TABLE_ROOTS:
            year = parts[4]
            if len(year) == 4 and year.isascii() and year.isdigit():
                return 5
        return 4 if len(parts) > 1 and parts[1] in {'DataBase', 'Interim', 'Export'} else 3
    if parts and parts[0] in {'models', 'results', '.logs', '.local_resources'}:
        return 3
    return 2


def format_size(value: int) -> str:
    number = float(value)
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'):
        if number < 1024 or unit == 'PiB':
            return f'{number:.2f} {unit}'
        number /= 1024
    raise AssertionError('unreachable')


def _business_date(parts: tuple[str, ...]) -> date | None:
    if any(part.startswith('.') for part in parts):
        return None
    if len(parts) == 6 and parts[0] == 'data' and parts[1] in DATED_TABLE_ROOTS:
        day = partition_date(parts[-1], prefix=f'{parts[3]}.', suffix='.feather')
        return day if day is not None and f'{day.year:04d}' == parts[4] else None
    if len(parts) == 5 and parts[:2] == ('data', 'Export') and parts[2] in FLAT_EXPORTS:
        return partition_date(parts[-1], prefix=f'{parts[3]}.', suffix='.feather')
    if len(parts) == 5 and parts[:3] == RCQUANT:
        return partition_date(parts[-1], prefix='', suffix='.feather')
    if len(parts) == 6 and parts[:3] == ('results', 'trade', 'backtest') and parts[4] == 'portfolio':
        return partition_date(parts[-1], prefix=f'{parts[3]}.', suffix='.feather')
    if len(parts) == 4 and parts[:3] == ('results', 'trade', 'trading_ports'):
        return partition_date(parts[-1], prefix='trading_ports.', suffix='.csv')
    return None


def scan_storage(root: str | Path, progress: Callable[[str], None | Any] | None = None, *,
                 on_node: Callable[[StorageNode, int | None], None] | None = None,
                 exclude: Path | None = None) -> StorageScan:
    root = Path(root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    if not hasattr(root.stat(), 'st_blocks'):
        raise RuntimeError('This platform does not expose allocated disk blocks (st_blocks).')
    started = datetime.now().astimezone().isoformat(timespec='seconds')
    errors: list[str] = []
    permission_errors = error_count = entries = 0
    seen: set[tuple[int, int]] = set()
    last_progress = time.monotonic()

    def error(node: StorageNode, exc: OSError) -> None:
        nonlocal error_count, permission_errors
        if isinstance(exc, PermissionError):
            permission_errors += 1
        node.complete = False
        error_count += 1
        if len(errors) < 100:
            errors.append(f'{node.path}: {exc}')

    filesystems: dict[int, FilesystemUsage] = {}
    directories: set[tuple[int, int]] = set()
    interim = root / 'data/Interim'
    mounts = {}
    expected = None
    initial_warning = ''
    try:
        mounts = linux_mounts()
        expected = expected_interim(interim)
        initial_warning = mount_warning(interim, expected, mounts.get(interim))
    except OSError:
        initial_warning = 'unverified'

    def filesystem(path: Path, device: int) -> FilesystemUsage:
        if device not in filesystems:
            usage = shutil.disk_usage(path)
            filesystems[device] = FilesystemUsage(filesystem_label(path, device, mounts), usage.total, usage.free)
        return filesystems[device]

    def walk(path: Path, parts: tuple[str, ...], visible: bool, parent_id: int | None = None) -> StorageNode:
        nonlocal entries, last_progress
        node = StorageNode('/'.join(parts) or '.', file_count=0)
        entries += 1
        node.node_id = entries
        if progress and time.monotonic() - last_progress >= 2:
            progress(f'Scanned {entries:,} entries: {node.path}')
            last_progress = time.monotonic()
        try:
            info = path.lstat()
            is_dir = stat.S_ISDIR(info.st_mode)
            node.is_dir = is_dir
            if stat.S_ISREG(info.st_mode):
                # Count paths even when hard links share their allocated blocks.
                node.file_count = 1
                if day := _business_date(parts):
                    node.date_start = node.date_end = day.isoformat()
            key = (info.st_dev, info.st_ino)
            if stat.S_ISLNK(info.st_mode):
                node.target = os.readlink(path)
            fs = filesystems.get(info.st_dev) or filesystem(path, info.st_dev)
            if parts == ('data', 'Interim'):
                node.filesystem = fs.label
            if is_dir and key in directories:
                if on_node:
                    on_node(node, parent_id)
                return node
            if is_dir:
                directories.add(key)
            if not is_dir and info.st_nlink > 1:
                if key in seen:
                    if on_node:
                        on_node(node, parent_id)
                    return node
                seen.add(key)
            node.size = node.own = info.st_blocks * 512
            fs.project += node.own
            if is_dir:
                if visible and len(parts) == 4 and parts[:3] == RCQUANT and not parts[-1].startswith(('.', '~')):
                    node.years = {}
                directories_only = visible and (
                    parts == RCQUANT or (
                        len(parts) == 4 and parts[0] == 'data'
                        and (parts[1] in DATED_TABLE_ROOTS or parts[:3] == RCQUANT)
                    )
                )
                with os.scandir(path) as iterator:
                    names = sorted(entry.name for entry in iterator)
                for name in names:
                    if path / name == exclude:
                        continue
                    child_parts = (*parts, name)
                    retain = visible and len(child_parts) <= display_depth(child_parts)
                    child = walk(path / name, child_parts, retain, node.node_id)
                    if node.years is not None and not child.is_dir and child.date_start is not None:
                        year = child.date_start[:4]
                        if year not in node.years:
                            node.years[year] = YearSummary()
                        node.years[year].add(child.size, child.date_start)
                    node.size += child.size
                    node.file_count = (node.file_count or 0) + (child.file_count or 0)
                    if child.date_start is not None and child.date_end is not None:
                        node.date_start = min(node.date_start or child.date_start, child.date_start)
                        node.date_end = max(node.date_end or child.date_end, child.date_end)
                    node.complete = node.complete and child.complete
                    node.has_children = True
                    # Include special directories under every displayed parent, even at the depth limit.
                    # An extra row carries its full subtree totals without embedding deeper rows.
                    special_dir = visible and child.is_dir and name.startswith(('.', '~'))
                    if special_dir or (retain and (child.is_dir or not directories_only)):
                        node.children.append(child)
                    else:
                        node.own += child.size
                        node.has_unlisted_children = True
        except OSError as exc:
            error(node, exc)
        if on_node:
            on_node(node, parent_id)
        return node

    node = walk(root, (), True)
    warning = initial_warning
    try:
        current = linux_mounts().get(interim)
        final_warning = mount_warning(interim, expected, current)
        if current != mounts.get(interim) or (initial_warning != 'unverified' and final_warning != initial_warning):
            warning = 'changed'
            node.complete = False
        # Show separate capacity budgets even if the expected bind is missing.
        for context in (Path('/'), expected):
            if context is not None and context.exists():
                filesystem(context, context.stat().st_dev)
    except OSError:
        warning = warning or 'unverified'
    disk = shutil.disk_usage(root)
    if progress:
        progress(f'Scan complete: {entries:,} entries, {format_size(node.size)}, {error_count} errors')
    return StorageScan(root, node, started, datetime.now().astimezone().isoformat(timespec='seconds'),
                       entries, disk.total, disk.free, errors, error_count,
                       filesystems=filesystems, interim_warning=warning, interim_source=str(expected or ''),
                       permission_errors=permission_errors)


def render_node(node: StorageNode, parent_size: int, depth: int = 1) -> str:
    """Shared escaped rendering for snapshot rows and lazily fetched rows."""
    escape = html.escape
    percentage = f'{node.size / parent_size:.1%}' if parent_size else '—'
    label = escape(node.path.rsplit('/', 1)[-1])
    warning = '' if node.complete else ' <strong>Incomplete</strong>'
    link = f' → {escape(node.target)}' if node.target is not None else ''
    if node.filesystem:
        link += f' <span class="fs-owner">{escape(node.filesystem)}</span>'
    children = ''.join(render_node(child, node.size, depth + 1)
                       for child in sorted(node.children, key=lambda child: (-child.size, child.path)))
    button = ('<button class="load-next" type="button" hidden>Load next level</button>'
              if node.is_dir and node.has_children and (not node.children or node.has_unlisted_children) else '')
    if not node.is_dir:
        kind = 'Link' if node.target is not None else 'File'
        return (f'<div class="node file" data-path="{escape(node.path, quote=True)}" '
                f'data-id="{node.node_id}" data-size="{node.size}">'
                f'<div class="entry-row"><span><small class="kind">{kind}</small> {label}{link}{warning}</span>'
                f'<b>{format_size(node.size)}</b><small>{percentage}</small></div></div>')
    description = ''
    if node.file_count is not None:
        description = f'{node.file_count:,} files'
        if node.date_start is not None:
            description += f' · Dates: {escape(node.date_start)} → {escape(node.date_end or node.date_start)}'
        description = f'<span class="description">{description}</span>'
    if node.years:
        # These rows summarize direct dated files. Local drill-down replaces them with real index rows.
        for year, group in sorted(node.years.items(), key=lambda item: (-item[1].size, item[0])):
            share = f'{group.size / node.size:.1%}' if node.size else '—'
            children += (f'<div class="node year" data-path="{escape(node.path, quote=True)}/{year}" data-size="{group.size}">'
                         f'<div class="entry-row"><span><small class="kind">Multiple files</small> {year}'
                         f'<span class="description">{group.files:,} files · Dates: {group.first} → {group.last}</span>'
                         f'</span><b>{format_size(group.size)}</b><small>{share}</small></div></div>')
    return (f'<details class="node" data-path="{escape(node.path, quote=True)}" '
            f'data-id="{node.node_id}" data-size="{node.size}" {"open" if depth == 0 else ""}>'
            f'<summary><span>{label}{link}{warning}{button}{description}</span><b>{format_size(node.size)}</b>'
            f'<small>{percentage}</small></summary><div class="children">{children}</div></details>')


def render_html(scan: StorageScan) -> str:
    escape = html.escape
    report_metadata = dict(version=1, root=str(scan.root), started=scan.started, finished=scan.finished,
                           report_id=scan.report_id, complete=scan.node.complete, error_count=scan.error_count,
                           permission_errors=scan.permission_errors, entries=scan.entries, interim_warning=scan.interim_warning)
    metadata_tag = '<script id="storage-metadata" type="application/json">' + json.dumps(report_metadata).replace('<', '\\u003c') + '</script>'

    fs_lines = []
    for fs in scan.filesystems.values():
        fs_lines.append(f'<li><b>{escape(fs.label)}</b> · <span data-term="usage">Project usage</span> {format_size(fs.project)}'
                        f' · <span data-term="free">Available</span> {format_size(fs.free)}'
                        f' · <span data-term="total">Capacity</span> {format_size(fs.total)}</li>')
    storage = '<section id="filesystems"><b data-term="filesystems">Filesystems</b><ul>' + ''.join(fs_lines) + '</ul>'
    warnings = {'missing': 'Expected bind mount missing', 'wrong-source': 'Unexpected bind source',
                'unverified': 'Mount information unavailable', 'changed': 'Mount changed during scan'}
    if scan.interim_warning:
        code = escape(scan.interim_warning)
        storage += (f'<p class="mount-warning"><strong data-term="{code}">{warnings[scan.interim_warning]}</strong>'
                    f' · data/Interim {escape(scan.interim_source)}</p>')
    storage += '</section>'
    errors = ''.join(f'<li>{escape(error)}</li>' for error in scan.errors)
    return '''<!doctype html><html lang="en"><meta charset="utf-8">''' + metadata_tag + '''
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Project Storage Report</title>
<style>
body{font:15px system-ui,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;background:#f5f7fb;color:#17243b}
header,.tree{background:white;padding:24px;border-radius:12px;margin-bottom:20px}h1{margin-top:0}
summary,.entry-row{padding:10px 4px;border-bottom:1px solid #e5e9f0;display:flex;gap:16px}
summary{cursor:pointer}summary:before{content:'▸'}details[open]>summary:before{content:'▾'}
summary span,.entry-row span{flex:1;overflow-wrap:anywhere}.entry-row:before{content:'·'}
summary b,.entry-row b{white-space:nowrap}summary small,.entry-row>small{width:64px;text-align:right}
.kind{color:#667085;font-size:11px}.children{margin-left:22px}
.description{display:block;color:#667085;font-size:12px;margin-top:4px}
.load-next{font:inherit;font-size:12px;padding:3px 7px;margin:0 0 0 10px}strong{color:#b54708}input,select,button{padding:9px;margin:5px}
input[type="search"]{min-width:240px}li{overflow-wrap:anywhere}[hidden]{display:none!important}
#filesystems{overflow-wrap:anywhere}#filesystems ul{margin:5px 0;padding-left:20px}.fs-owner{font-size:12px;color:#667085}
@media(max-width:600px){body{padding:0 8px}header,.tree{padding:12px}.children{margin-left:8px}summary,.entry-row{gap:5px}input[type="search"]{min-width:0;max-width:100%}}
</style><header><h1>Project Storage Report</h1>''' + f'''
<meta name="storage-report-id" content="{scan.report_id}">
<p>Root: {escape(str(scan.root))}</p>
<p>Project usage: <b>{format_size(scan.node.size)}</b> · Status: {'Complete' if scan.node.complete else 'Incomplete'} · Scanned entries: {scan.entries:,}</p>
{storage}
<p>Started: {escape(scan.started)} · Finished: {escape(scan.finished)}</p>
<p>Sizes use allocated disk blocks, including directories themselves. Do not add parent and child totals together. Symbolic links are not followed; hard links are counted only at the first path in stable traversal order.
Totals include all deeper contents. File counts include regular file paths (including each hard link), excluding directories and symbolic links.
Date ranges use valid YYYYMMDD dates at the end of file stems, including deeper contents; undated files are ignored. Incomplete rows may have partial counts and date ranges.
RCQuant year totals group only directly contained dated files; other contents remain in the dataset total.
Files may change during the scan. Mounted directories on other filesystems are included; available space is shown separately for each filesystem.</p>
<p id="browse-status">Static report: choose local browsing when starting Project Storage Report to explore deeper files and folders. Attachments do not connect to a local service.</p>
<label>Search loaded paths <input id="search" type="search" placeholder="e.g. DataBase or gru"></label>
<label>Sort siblings <select id="sort"><option value="size">Size (largest first)</option><option value="name">Path name</option></select></label>
<label><input id="hide-special" type="checkbox" checked>Hide names starting with . or ~ (totals unchanged)</label>
<button id="expand">Expand all</button><button id="collapse">Collapse all</button></header>
<main class="tree">{render_node(scan.node, scan.node.size, 0)}</main>
<footer><h2>Scan errors: {scan.error_count}</h2><p>Showing up to the first 100 errors.</p><ul>{errors}</ul></footer>
''' + '''<script>
const storageBase = null; // STORAGE_SESSION
const allNodes=()=>[...document.querySelectorAll('.node')];
function isSpecialPath(path){
 return path!=='.' && path.split('/').some(part=>part.startsWith('.')||part.startsWith('~'));
}
function applySearch(reset=false){
 const nodes=allNodes();
 const q=document.querySelector('#search').value.toLowerCase();
 const hideSpecial=document.querySelector('#hide-special').checked;
 for(const node of [...nodes].reverse()){
  const match=node.dataset.path.toLowerCase().includes(q);
  const descendant=[...(node.querySelector('.children')?.children||[])].some(child=>!child.hidden);
  node.hidden=(hideSpecial&&isSpecialPath(node.dataset.path)) || (!!q&&!match&&!descendant);
  if(node.tagName==='DETAILS'){
   if(q) node.open=!node.hidden;
   else if(reset) node.open=node===nodes[0];
  }
 }
}
function applySort(){
 const mode=document.querySelector('#sort').value;
 for(const container of document.querySelectorAll('.children')){
  const children=[...container.children];
  children.sort((a,b)=>mode==='size' ? Number(b.dataset.size)-Number(a.dataset.size)||a.dataset.path.localeCompare(b.dataset.path) : a.dataset.path.localeCompare(b.dataset.path));
  container.append(...children);
 }
}
document.querySelector('#search').oninput=()=>applySearch(true);
document.querySelector('#hide-special').onchange=()=>applySearch();
applySearch();
document.querySelector('#sort').onchange=applySort;
document.querySelector('#expand').onclick=()=>allNodes().filter(n=>n.tagName==='DETAILS').forEach(node=>node.open=true);
document.querySelector('#collapse').onclick=()=>allNodes().filter(n=>n.tagName==='DETAILS').forEach((node,i)=>node.open=i===0);
function enableLoading(){
 if(storageBase) document.querySelectorAll('.load-next').forEach(button=>button.hidden=false);
}
if(storageBase){
 document.querySelector('#browse-status').textContent='Local browsing: loading the original scan snapshot without rescanning the disk.';
 enableLoading();
}
document.querySelector('.tree').addEventListener('click',async event=>{
 const button=event.target.closest('.load-next');
 if(!button) return;
 event.preventDefault(); event.stopPropagation();
 if(!storageBase||button.disabled) return;
 const node=button.closest('details.node');
 button.disabled=true; button.textContent='Loading…';
 const controller=new AbortController();
 const timeout=setTimeout(()=>controller.abort(),15000);
 try{
  const response=await fetch(storageBase+'children?id='+encodeURIComponent(node.dataset.id),
                             {signal:controller.signal,credentials:'omit'});
  if(!response.ok) throw new Error('HTTP '+response.status+': '+await response.text());
  const data=await response.json();
  node.querySelector('.children').innerHTML=data.html;
  node.open=true; button.remove(); enableLoading(); applySort(); applySearch();
 }catch(error){
  button.disabled=false;
  const reason=error.name==='AbortError' ? 'Request timed out' : error.message;
  button.textContent='Load failed — retry ('+reason+')';
  button.title='Check that the local browsing service is still running. '+error.message;
 }finally{
  clearTimeout(timeout);
 }
});
</script></html>'''


def write_report(scan: StorageScan, output: str | Path) -> Path:
    """Create a report only after the scan, without replacing existing reports."""
    output = Path(output).expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        stream.write(render_html(scan))
    return output


def generate_report(root: str | Path, output: str | Path,
                    progress: Callable[[str], Any] | None = None) -> tuple[StorageScan, Path]:
    """Stage a same-scan directory index and publish HTML last, without overwriting."""
    from .storage_browser import SnapshotIndex

    output = Path(output).expanduser().absolute()
    index = output.with_suffix('.sqlite3')
    if output == index:
        raise ValueError('Report output must not use the .sqlite3 extension')
    if output.exists() or index.exists():
        raise FileExistsError(f'Report or index already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.storage-stage-', dir=output.parent) as temporary:
        stage = Path(temporary).resolve()
        with SnapshotIndex(stage / 'index.sqlite3') as writer:
            scan = scan_storage(root, progress, on_node=writer.add, exclude=stage)
            content = render_html(scan)
            writer.finish(scan, content)
        staged_html = stage / 'report.html'
        staged_html.write_text(content, encoding='utf-8')
        # Atomic no-clobber publication; an interrupted run can leave an orphan index,
        # but never an HTML report referring to an unfinished index.
        os.link(stage / 'index.sqlite3', index)
        try:
            os.link(staged_html, output)
        except BaseException:
            index.unlink()
            raise
    return scan, output
