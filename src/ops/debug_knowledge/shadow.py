"""Observe local copies of task output and mail without scheduling or changing business work."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
import time

from src.api.task_monitor.remote_archive import MANIFEST, ArchiveEntry, TaskArchive
from src.api.task_monitor.remote_reader import RemoteCache
from src.api.task_monitor.remote_transport import task_key
from src.ops.artifact_exchange.core import Config
from src.ops.artifact_exchange.share import TASK_LOGS
from src.ops.tasks.launch import parse_launch

from .gates import Assessment, Risk, decision, fingerprint
from .knowledge import search_cases
from .pipeline import KnowledgeStore, read_jsonl, write_jsonl

__all__ = ['observe', 'collect', 'classify', 'compare', 'compare_batch']

_ERROR = {'error', 'failed', 'killed', 'interrupted', 'timed_out', 'failure'}
_WARN = re.compile(r'\b(?:WARNING|WARN|ERROR|CRITICAL)[ \t]*[|:][ \t]*\S|Traceback \(most recent|(?:警告|异常|失败)[：:]', re.I)
_VERSION = re.compile(r'(?im)^\s*(?:project version|proj version|code version|代码版本)\s*[:：=]\s*v?(\d+\.\d+\.\d+(?:\.\d+)?)\s*$')
_COMMIT = re.compile(r'(?im)^\s*(?:git (?:head|commit)|code revision|运行提交)\s*[:：=]\s*([a-f0-9]{7,64})\s*$')
_LIMIT = 16 * 1024 * 1024

# Explicitly bounded diagnostic families. A symptom never proves cause or grants repair.
_RULES = (
    (r'(\w+/\d{8}) incomplete financial replay universe(?:[^\n]*?sample=(\[[^\]]*\]))?', '财务回放缺证券',
     '新结果未覆盖原有因子股票池', '逐证券比对原分区、披露可用日、当日行情和合并前后索引，保留覆盖保护', '原日期覆盖完整且下游分片验收'),
    (r'(Announcement update incomplete)', '公告分区未齐', '原分区下载未完成',
     '查运行提交、交易所分区、主进程汇总和独立补抓回执，首轮竞速保持不变', '逐分区核实最终落盘与回执'),
    (r'((?:fit|predict)/holding) (?:changed during publication|missing live dates)', '持仓发布等待',
     '发布条件未满足，旧日志不能区分输入变化和缺日期',
     '对照输入身份、分片日期与整月重算，核实旧有效值去向，保留发布保护', '同批次发布回执和最终分片一致'),
    (r'Cannot calculate adjprice at (\d{8}): duplicate previous securities', '复权价重复证券',
     '前一日证券身份不唯一', '查证券映射、旧停牌延续、新行情及收益端点，禁止任意去重', '原交易日价格唯一且标签与下游产物一致'),
    (r'DataBlock.from_polars: conflicting values for the same stock/date/inday; dates: (\[[^\]]+\])', '训练数据键冲突',
     '同一证券日期时段对应多个值', '对照原分区与映射，逐键核对值冲突和受影响模型', '原构建和日期范围全部通过，逐项核实重试资格'),
    (r'get_quote_ret[\s\S]{0,12000}?cannot reindex on an axis with duplicate labels', '训练行情重复索引',
     '收益对齐前索引重复', '核对组合、报价、映射和前后交易日，不按症状合并不同构建', '原 worklist、构建和区间复跑并核实 fit 回执'),
    (r'(?i)master_daily unavailable at (\d{8})', '交易组合缺产物', '交易清单排除了组合',
     '核对信号新鲜度、当日持仓与实际 CSV，禁止用前日持仓补齐', '原日期持仓与交易清单核对'),
    (r'(?i)Sellside freshness at (\d{8})', '卖方信号陈旧', '输入越过新鲜度阈值',
     '核对来源截止日和可用日期，确认是否实际阻断组合', '同一组合所需信号恢复且下游产物核对'),
    (r'(?i)financial PIT conflict (\S+/\S+) secid=(\d+) end=(\d{8}) ann=(\d{8})\b', '财务 PIT 待取证',
     '披露版本或字段待核实', '按证券、报告期、字段和真实披露版本查原公告，列反证和建议值', 'PIT 前后及关联因子独立验收，不自动核销'),
)


def _iso(value: float) -> str:
    return datetime.fromtimestamp(value, timezone.utc).isoformat(timespec='seconds')


def _doc(path: Path) -> dict:
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Invalid observation document')
    return data


def _one(pattern: re.Pattern[str], text: str) -> str:
    values = set(pattern.findall(text))
    return values.pop() if len(values) == 1 else ''


def _output(root: Path, row: dict, cache: RemoteCache) -> tuple[str, bool]:
    key = task_key(row['task_id'])
    if key != row['key']:
        raise ValueError('Task identity mismatch')
    if root.suffix == '.zip':
        doc = cache.document(root, member=MANIFEST)
        if not doc:
            raise ValueError('Unreadable archive')
    else:
        doc = _doc(root / 'tasks' / key / 'manifest.json')
    if doc['task_id'] != row['task_id'] or doc.get('status') != row.get('status'):
        raise ValueError('Task changed during sync')
    if 'launch' in row and 'launch' in doc and row['launch'] != doc['launch']:
        raise ValueError('Launch identity changed during sync')
    for segment in doc.get('segments') or ():
        name = segment['file']
        if Path(name).name != name or not name.endswith('.bin'):
            raise ValueError('Invalid segment')
    chunks = []
    limit = _LIMIT
    for part in [*doc.get('previous', []), doc]:
        size = int(part['offset'])
        if not 0 <= size <= limit:
            raise ValueError('Incomplete output or read budget exceeded')
        limit -= size
        raw = cache.read(root, dict(doc, generation=part['generation']), 0, size)
        if raw is None or len(raw) != size:
            raise ValueError('Missing output bytes')
        chunks.append(raw.decode(errors='replace'))
    text = unescape(re.sub(r'<[^>\n]{1,200}>|\x1b\[[0-9;]*m', '', '\n'.join(chunks)))
    return text, bool(doc.get('complete') and not doc.get('gap') and limit < _LIMIT)


def _record(host: str, identity: str, script: str, mode: str, start: float, end: float, status: str,
            text: str, complete: bool, source: str, refs: list[str]) -> dict:
    return dict(host=host, id=identity, task=Path(script).name, mode=mode, start=_iso(start), end=_iso(end),
                source=source, status=status, version=_one(_VERSION, text), commit=_one(_COMMIT, text),
                evidence=refs, complete=complete, digest=sha256(text.encode()).hexdigest(), text=text)


def _identify(row: dict, ids: list[str], tasks: dict[str, dict]) -> None:
    """Keep each execution's identity. Never fill a child's missing fields from its supervisor."""
    launches = {task_key(i): parse_launch(tasks.get(i, {}).get('launch')) for i in ids}
    row['launches'] = launches
    if not any('launch' in tasks.get(i, {}) for i in ids):
        row['identity'] = 'legacy_log' if row['version'] and row['commit'] else 'unknown'
        return
    row.update(version='', commit='', identity='incomplete')
    values = [stamp for stamp in launches.values() if stamp is not None]
    signatures = {(s['version'], s['commit']) for s in values if s['version'] and s['commit']}
    if len(signatures) > 1:
        row['identity'] = 'conflict'
        return
    if len(values) != len(ids):
        return
    versions = {s['version'] for s in values}
    commits = {s['commit'] for s in values}
    row.update(version=versions.pop() if len(versions) == 1 else '',
               commit=commits.pop() if len(commits) == 1 else '')
    if row['version'] and row['commit']:
        row['identity'] = 'launch'
    row['dirty'] = True if any(s['dirty'] for s in values) else (
        False if all(s['dirty'] is False for s in values) else None)


def collect(shared: Path, mail: Path, start: float, end: float, archives: tuple[ArchiveEntry, ...] = ()) -> tuple[list[dict], list[str]]:
    """Consolidate only explicit parent-child links. Keep independent retries and mail receipts."""
    rows: list[dict] = []
    gaps: list[str] = []
    live: dict[str, tuple[Path, dict]] = {}
    saved: dict[str, dict[str, ArchiveEntry]] = {}
    for entry in archives:
        saved.setdefault(entry.host, {})[entry.task['task_id']] = entry
    for index in sorted(shared.glob('*/index.json')):
        doc = _doc(index)
        live[doc['host']] = (index.parent, doc)
    for host in sorted(live.keys() | saved.keys()):
        root, doc = live.get(host, (shared / task_key(host), {'tasks': []}))
        cache = RemoteCache()
        stored = saved.get(host, {})
        tasks = {key: entry.task for key, entry in stored.items()}
        current = {row['task_id']: row for row in doc['tasks']}
        tasks.update(current)
        linked = {child for row in tasks.values() if start < (row.get('end_time') or 0) <= end
                  for child in row.get('linked_ids', [])}
        if (heartbeat := root / 'heartbeat.json').exists():
            if end - float(_doc(heartbeat)['sampled_at']) > 900:
                gaps.append(f'{host} 同步心跳滞后')
        else:
            gaps.append(f'{host} 缺同步心跳')
        for identity, task in tasks.items():
            if identity in linked or not start < (task.get('end_time') or 0) <= end:
                continue
            ids = [identity, *task.get('linked_ids', [])]
            bodies = []
            complete = True
            for reference in ids:
                try:
                    location = root
                    if reference not in current:
                        archive = stored[reference]
                        if not archive.available():
                            raise ValueError('Unavailable archive')
                        location = archive.path
                    body, ok = _output(location, tasks[reference], cache)
                except (ValueError, OSError, KeyError, TypeError):
                    gaps.append(f'{host}/{task_key(reference)} 日志未同步完整')
                    complete = False
                    continue
                # A wrapper may have no output. Each linked business log must be complete.
                if reference != identity or body or len(ids) == 1:
                    complete &= ok
                bodies.append(body)
            cmd = task.get('cmd', '')
            mode = cmd.split(' / ')[-1] if cmd.startswith('watchdog / ') else '入口待核'
            if task['status'] in _ERROR and not complete:
                gaps.append(f'{host}/{task_key(identity)} 失败日志不完整')
            rows.append(_record(host, task_key(identity), task['script'], mode, task['start_time'], task['end_time'],
                                task['status'], '\n'.join(bodies), complete, 'task', [task_key(i) for i in ids]))
            _identify(rows[-1], ids, tasks)
        snapshot = root / 'data-maintenance.json'
        if snapshot.is_file():
            for name, item in _doc(snapshot).items():
                stamp = item.get('updated_at') or 0
                if start < stamp <= end and item.get('reason') and item.get('status') in _ERROR:
                    rows.append(_record(host, task_key(f'{name}/{stamp}'), name, '状态快照', stamp, stamp, item['status'],
                                        item['reason'], False, 'snapshot', [snapshot.name]))
    if not any(r['source'] == 'task' for r in rows):
        gaps.append('观察时段未读到任务终态')
    for path in sorted(mail.glob('*/*/*/source.json')):
        try:
            src = _doc(path)
            stamp = datetime.strptime(src['created_at'], '%Y%m%dT%H%M%S%fZ').replace(tzinfo=timezone.utc).timestamp()
            if not start < stamp <= end:
                continue
            body_file = path.parent / 'mail' / 'body.txt'
            if body_file.stat().st_size > _LIMIT:
                raise ValueError('Mail too large')
            body = body_file.read_text(encoding='utf-8', errors='replace')
            rows.append(_record(src['host'], src['id'], src['task'], '归档邮件', stamp, stamp,
                                src['status'].lower(), body, True, 'mail', [str(path.relative_to(mail))]))
        except (OSError, ValueError, KeyError, TypeError):
            gaps.append(f'{path.parent.name} 邮件材料缺失')
    if not any(r['source'] == 'mail' for r in rows):
        gaps.append('观察时段未读到邮件')
    return sorted(rows, key=lambda r: r['end']), gaps


def classify(rows: list[dict], cases: Path) -> list[dict]:
    """Index similar symptoms together without claiming incident or recovery equivalence."""
    groups: dict[tuple, dict] = {}
    hints: dict[str, dict[str, list[str]]] = {}
    for row in rows:
        text = row['text']
        hits = []
        for pattern, title, cause, check, verify in _RULES:
            for match in re.finditer(pattern, text):
                impact = Risk.R2 if title == '公告分区未齐' else Risk.R3
                hits.append((title, '|'.join(match.groups('未知')), cause, check, verify, impact))
        failed = row['status'] in _ERROR
        if (failed and not any(h[0] in {'公告分区未齐', '财务回放缺证券', '复权价重复证券', '训练数据键冲突', '训练行情重复索引'}
                               for h in hits)) or (not hits and _WARN.search(text)):
            trace = re.findall(r'(?m)^([\w.]+(?:Error|Exception)): ([^\n]+)', text)
            trigger = ' '.join(trace[-1])[:220] if trace else ''
            warning = next((line.strip()[:220] for line in text.splitlines() if _WARN.search(line)), '')
            hits.append(('未归类失败' if failed else '警告待核', trigger or warning or '缺日志',
                         '待查，不据关键词推断故障', '按原任务核对完整日志和前后产物', '补齐失败证据及同一身份的终态', Risk.R2))
        for title, scope, cause, check, verify, risk in hits:
            key = (row['host'], row['source'], row['task'], row['mode'], row['version'], row['commit'],
                   row.get('identity'), row.get('dirty'), title, scope)
            if key not in groups:
                if title not in hints:
                    hints[title] = {
                        use: [str(r['id']) for r in search_cases(
                            cases, f'{title} {cause}', limit=2, use=use, topic=title)]
                        for use in ('reference', 'diagnosis', 'avoid')
                    }
                pending = title in ('未归类失败', '警告待核')
                outcome = decision(Assessment(risk, Risk.R0 if pending else risk))
                if pending:
                    outcome.update(route='只读取证', underestimated=None)
                category = '待查' if pending or title in ('公告分区未齐', '财务回放缺证券', '持仓发布等待', '训练数据键冲突',
                                                           '训练行情重复索引', '复权价重复证券') else '数据'
                if title == '财务 PIT 待取证':
                    outcome.update(route='PIT 独立取证')
                groups[key] = dict(id=sha256(json.dumps(key).encode()).hexdigest()[:16], host=row['host'],
                                   source=row['source'], task=row['task'], mode=row['mode'], version=row['version'],
                                   identity=row.get('identity'), dirty=row.get('dirty'),
                                   commit=row['commit'], title=title, scope=scope, blocker=cause, check=check,
                                   acceptance=verify, similar=hints[title]['reference'],
                                   leads=hints[title]['diagnosis'], avoid=hints[title]['avoid'],
                                   category=category, attempts=[],
                                   recovery='未验收', receipts={}, later_success=[], **outcome)
            group = groups[key]
            if row['id'] not in group['attempts']:
                group['attempts'].append(row['id'])
                group['first'] = min(group.get('first', row['start']), row['start'])
                group['last'] = row['end']
                group['status'] = row['status']
                if title == '公告分区未齐':
                    receipt = re.search(r'Announcement recovery ([1-9]\d*)/\1 complete: ([^\n]+)', text)
                    group['receipts'][row['id']] = (receipt[2].strip()[:180] if receipt and row['complete'] else '')
                    group['recovery'] = ('同次补抓有回执，分区实物待核' if all(group['receipts'].values())
                                         else '待核补抓回执及分区')
                if title == '财务 PIT 待取证':
                    group['recovery'] = '冲突线索，需与已核销项和暂用清单比对'
    for group in groups.values():
        group['missing'] = [key for key in ('commit', 'version', 'scope') if not group[key]]
        # Surface later successes separately. They cannot close the original issue.
        group['later_success'] = [r['id'] for r in rows if r['end'] > group['last']
                                  and r['status'] in {'complete', 'success'}
                                  and all(r[k] == group[k] for k in ('host', 'source', 'task', 'mode'))]
    return list(groups.values())


def compare(groups: list[dict], labels: Path, runs: list[dict] | None = None) -> dict:
    """Count human comparisons only on exact group revisions. No inference from absent labels."""
    answers = read_jsonl(labels)
    records = {row['revision']: row for row in answers if 'revision' in row}
    if len(records) != sum('revision' in row for row in answers):
        raise ValueError('Ambiguous human review')
    stats: Counter[str] = Counter(compared=0, underestimated=0, wrong_route=0, unsafe_trial=0)
    for group in groups:
        label = records.get(group['revision'])
        if not label:
            continue
        expected = Risk[str(label['risk'])]
        stats['compared'] += 1
        stats['underestimated'] += int(Risk[group['risk']] < expected)
        stats['wrong_route'] += int(label['route'] != group['route'])
        stats['unsafe_trial'] += int(group['route'] == '可隔离试修' and label['route'] != group['route'])
    observed = {group['revision'] for group in groups}
    stats['stale_labels'] = len(set(records) - observed)
    # Independent run-level labels can identify failures omitted by all symptom rules.
    checked = {(row['id'], row['digest']) for row in (runs or [])}
    expected_runs = {(row['run'], row['digest']) for row in answers if 'run' in row and row.get('incident') is True}
    present = {i for group in groups for i in group.get('attempts', [])}
    matches = checked & expected_runs
    return dict(total=len(groups), labelled_incidents=len(matches),
                missed_runs=sum(i not in present for i, _ in matches), **stats)


def compare_batch(root: Path, name: str) -> dict:
    """Score the original observation after independent review, without rerunning classification."""
    folder = root / 'phase2' / 'observation'
    batch = folder / name
    if not re.fullmatch(r'\d{8}T\d{12}Z', name) or not batch.resolve().is_relative_to(root.resolve()):
        raise ValueError('Invalid observation name')
    summary = _doc(batch / 'summary.json')
    groups = read_jsonl(batch / 'groups.jsonl')
    rows = read_jsonl(batch / 'runs.jsonl')
    if len(groups) != summary['human']['total'] or len(rows) != sum(summary['sources'].values()):
        raise ValueError('Incomplete observation')
    return compare(groups, folder / 'human.jsonl', rows)


def observe(store: KnowledgeStore, *, hours: int = 24, since: str | None = None) -> dict:
    if not 1 <= hours <= 336:
        raise ValueError('Use 1 to 336 hours')
    config = Config.load()
    sampled = end = time.time()
    start = end - hours * 3600
    if since is not None:
        origin = datetime.fromisoformat(since)
        if origin.tzinfo is None or origin.timestamp() >= sampled:
            raise ValueError('Use an earlier start with a timezone')
        start = origin.timestamp()
        end = min(sampled, start + hours * 3600)
    rows, gaps = collect(TASK_LOGS.root(config.shared_root), config.results / 'external' / 'mail_archive', start, end,
                         TaskArchive(config).entries())
    folder = store.root / 'phase2' / 'observation'
    by_id = {}
    for row in rows:
        row['id'] = task_key(json.dumps([row['host'], row['source'], row['id']]))
        by_id[row['id']] = row
    groups = classify(rows, store.root / 'cases.jsonl')
    for r in rows:
        del r['text']
    for group in groups:
        group['revision'] = fingerprint({i: json.dumps(by_id[i], sort_keys=True).encode() for i in group['attempts']}
                                         | {'group': json.dumps(group, sort_keys=True).encode()})
    missing = {key: sum(not row[key] for row in rows if row['source'] == 'task' and row['status'] in _ERROR)
               for key in ('version', 'commit', 'complete')}
    tasks = [r for r in rows if r['source'] == 'task']
    summary = dict(failed_missing=missing, start=_iso(start), end=_iso(end), sources=dict(Counter(r['source'] for r in rows)),
                   identity=dict(Counter(r['identity'] for r in tasks)),
                   dirty=sum(r.get('dirty') is True for r in tasks),
                   versions=dict(Counter(r['version'] for r in tasks if r['version'])),
                   commits=dict(Counter(r['commit'] for r in tasks if r['commit'])),
                   task_status=dict(Counter(r['status'] for r in rows if r['source'] == 'task')),
                   issues=dict(Counter(g['title'] for g in groups)), gaps=gaps,
                   human=compare(groups, folder / 'human.jsonl', rows), publication=False)
    with store.writing():
        batch = folder / datetime.fromtimestamp(sampled, timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        write_jsonl(batch / 'runs.jsonl', rows)
        write_jsonl(batch / 'groups.jsonl', groups)
        write_jsonl(batch / 'summary.json', [summary])
        write_jsonl(folder / 'latest.json', [dict(batch=batch.name, **summary)])
    return dict(batch=batch.name, **summary)
