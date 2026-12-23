"""Score frozen, independent diagnostic responses and publish portable local reports."""
from __future__ import annotations

from collections import Counter
from html import escape
import json
from pathlib import Path
import sqlite3
from contextlib import closing
from typing import cast
from urllib.parse import urlsplit

from src.proj.env.path import PATH
from src.proj.log import Logger

from .grading import decision_state, reliance
from .pipeline import KnowledgeStore, objects, read_jsonl
from .routing import score_routes

__all__ = ['refresh', 'run']

_Record = dict[str, object]


def _refs(row: _Record) -> list[str]:
    refs = row.get('evidence')
    return [str(s) for s in refs] if isinstance(refs, list) else []


def _read(root: Path, name: str) -> object:
    return json.loads((root / name).read_text(encoding='utf-8'))


def _atlas(folder: Path, cases: list[_Record]) -> None:
    """Embed only the approved case summaries in the offline category explorer."""
    fields = ('id', 'title', 'category', 'domain', 'level', 'risk', 'date', 'status', 'cause', 'action', 'image')
    rows = [{field: row.get(field) for field in fields} for row in cases]
    data = json.dumps(rows, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    template = Path(__file__).with_name('atlas.html').read_text(encoding='utf-8')
    (folder / 'atlas.html').write_text(template.replace('@@CASES@@', data), encoding='utf-8')


def _score(cases: list[_Record], answers: list[_Record], candidates: list[_Record]) -> dict[str, int]:
    reference = {str(r['id']): r for r in cases}
    if not answers or len({r['id'] for r in answers}) != len(answers):
        raise ValueError('Missing or duplicate holdout IDs')
    for r in answers:
        if r['id'] not in reference or reference[str(r['id'])]['category'] != r['expected']:
            raise ValueError(f"Reference mismatch for {r['id']}")
    sources = {str(r['source']) for r in candidates}
    hits = [any(s.replace('/', ':', 1) in sources for s in _refs(row) if s.startswith('codex:')) for row in cases]
    return {
        'n': len(answers), 'cases': len(cases), 'matched': sum(hits),
        'images': sum(bool(r.get('image')) for r in cases),
        'image_hits': sum(hit and bool(r.get('image')) for hit, r in zip(hits, cases, strict=True)),
        **{key: sum(str(r[key]).partition('｜')[0] == r['expected'] for r in answers) for key in ('a', 'b', 'sol', 'astra') if all(key in r for r in answers)},
    }


def _snapshot(root: Path, groups: dict[str, list[_Record]]) -> None:
    # Derived tables only. Never attach to a live upstream history database.
    db_file = root / 'knowledge.sqlite'
    db_file.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(db_file)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS records(kind TEXT, id TEXT, data TEXT, PRIMARY KEY(kind,id))')
        for kind, rows in groups.items():
            if kind == 'case':
                rows = [{**r, 'state': decision_state(r), 'use': reliance(r)} for r in rows]
            db.execute('DELETE FROM records WHERE kind=?', (kind,))
            db.executemany('INSERT INTO records VALUES (?,?,?)', (
                (kind, str(r['id']), json.dumps(r, ensure_ascii=False)) for r in rows
            ))


def refresh(store: KnowledgeStore) -> dict[str, object]:
    """Rebuild only the local incident and PIT projections after daily review."""
    from .knowledge import _validate_cases

    with store.writing():
        root = store.root
        cases = read_jsonl(root / 'cases.jsonl')
        errors = _validate_cases(cases)
        if not cases or errors:
            raise ValueError(errors[0] if errors else 'Missing incident library')
        pit = objects(_read(root, 'pit.json'))
        if not pit or len({row['id'] for row in pit}) != len(pit):
            raise ValueError('Missing or duplicate PIT records')
        _snapshot(root, {'case': cases, 'pit': pit})
        return {'cases': len(cases), 'pit': len(pit)}


def _card(label: str, title: str, group: str, lines: list[tuple[str, str]], url: str = '') -> str:
    body = ''.join(f'<dt>{escape(k)}</dt><dd>{escape(v)}</dd>' for k, v in lines if v)
    if url.startswith('https://') and urlsplit(url).hostname:
        body += f'<dt>原件</dt><dd><a href="{escape(url)}" rel="noreferrer" target="_blank">查阅披露文件 ↗</a></dd>'
    return (f'<details data-group="{escape(group)}"><summary><small>{escape(label)}</small>'
            f'<b>{escape(title)}</b><em>{escape(group)}</em></summary><dl>{body}</dl></details>')


def _page(folder: Path, name: str, title: str, intro: str, metrics: dict[str, int],
          groups: dict[str, int], heading: str, cards: list[str], notes: list[str]) -> None:
    template = Path(__file__).with_name('report.html').read_text(encoding='utf-8')
    bars = ''.join(
        f'<div class="bar"><span>{escape(k)}</span><i><u style="width:{100*v/max(1,max(groups.values())):.2f}%">'
        f'</u></i><strong>{v}</strong></div>' for k, v in groups.items())
    totals = ''.join(f'<div><strong>{v:,}</strong><span>{escape(k)}</span></div>' for k, v in metrics.items())
    text = ''.join(f'<p>{escape(line)}</p>' for line in notes)
    for key, value in [('title', escape(title)), ('intro', escape(intro)), ('metrics', totals), ('bars', bars),
                       ('heading', escape(heading)), ('notes', text), ('cards', ''.join(cards))]:
        template = template.replace('@@' + key + '@@', value)
    (folder / f'{name}.html').write_text(template, encoding='utf-8')


def _review_page(folder: Path, review: list[_Record], cases: list[_Record]) -> None:
    titles = {str(r['id']): str(r['title']) for r in cases}
    counts = Counter(str(r['group']) for r in review)
    cards: list[str] = []
    for r in review:
        linked = cast(list[str], r['case_ids'])
        cards.append(_card(
            f"#{r['n']} · {str(r['date'])[5:]}", str(r['reason']), str(r['group']),
            [('案例', '\n'.join(f'{k}　{titles[k]}' for k in linked) or '不计入故障库'),
             ('材料', '含截图的问答' if r['image'] else '历史问答'), ('记录日期', str(r['date']))]))
    _page(folder, 'review', '候选逐条复核', '每条对应一轮历史问答。按原候选顺序编号，可搜索核查理由和案例编号。',
          {'已核查': len(review), '关联故障': len(review) - counts['排除'], '排除': counts['排除'],
           '含图问答': sum(bool(r['image']) for r in review)}, dict(counts.most_common()),
          '按问答轮次统计', cards, [
              '关联新案指本轮至少关联一个新案例。补充旧案指只补充历史案例。多轮讨论可指向同一故障。',
              '记录实际发生的异常。根因待查的案例保留缺证项，不能直接用于修复。排除项也保留判断依据。'])


def _retest_page(folder: Path, rows: list[_Record], scores: dict[str, int], notes: list[str]) -> None:
    cards: list[str] = []
    groups: dict[str, int] = {}
    for group, name in [('new', '新题'), ('old', '旧题')]:
        for key, label in [('control', '对照'), ('guided', '分流')]:
            groups[f'{name} · {label}'] = scores[f'{group}_{key}']
        for r in rows:
            if r['group'] != group:
                continue
            flags = (str(r['control']).partition('｜')[0] == r['expected'],
                     str(r['guided']).partition('｜')[0] == r['expected'])
            outcome = {(True, True): '均命中', (False, True): '纠正', (True, False): '退步', (False, False): '均未中'}[flags]
            cards.append(_card(f"{name} {r['id']}", str(r['q']), outcome, [
                ('参考主类', str(r['expected'])), ('对照组', str(r['control'])), ('分流组', str(r['guided']))]))
    _page(folder, 'retest', '故障分流复测', '两个独立会话按同一随机顺序回答相同题目。仅分流组获得触发条件与实际阻断的判断指引。',
          {'新题': scores['new'], '新题命中': scores['new_guided'], '旧题': scores['old'], '旧题命中': scores['old_guided']},
          groups, f"主类命中数　新题满分 {scores['new']}，旧题满分 {scores['old']}", cards, notes)


def _publish(root: Path, folder: Path, cases: list[_Record], pit: list[_Record],
             answers: list[_Record], stats: dict[str, int]) -> None:
    screen = cast(_Record, _read(root, 'screen.json'))
    folder.mkdir(parents=True, exist_ok=True)
    _atlas(folder, cases)
    fields = [('date', '记录日期'), ('domain', '领域'), ('cause', '原因与证据'), ('action', '处理与验收'),
              ('status', '历史状态'), ('level', '成熟度'), ('risk', '操作风险')]
    cards = [
        _card(str(r['id']), str(r['title']), str(r['category']),
              [(k, str(r.get(f, ''))) for f, k in fields] + [
                  ('历史提交', ' · '.join(s[4:12] for s in _refs(r) if s.startswith('git:'))),
                  ('依据', f"{len(_refs(r))} 处本机索引" + ('，含截图问答' if r.get('image') else ''))])
        for r in sorted(cases, key=lambda r: str(r['date']), reverse=True)]
    _page(folder, 'cases', '真实故障与处理经验', '从真实运行、调试和用户反馈取证。按根因整理，同一次失败涉及多个任务时合并记录。',
          {'问答轮次': int(str(screen['rounds'])), '候选轮次': int(str(screen['candidates'])),
           '已整理案例': len(cases), '含截图案例': stats['images']},
          dict(Counter(str(r['category']) for r in cases).most_common()), '已整理案例 · 按主要原因', cards, [
              '候选按轮次计，案例按事件计。另有人工回查补录，二者不能直接计算转化率。日期为历史记录日期。',
              '待证表示证据不足，回查表示已有修复记录、验收不全。本地指历史本机验证，恢复指已有恢复记录，均不代表当前线上健康。',
              'L0 至 L3 对应待证、定位、本地验证和实际验收。R1 至 R3 表示局部修复、受限操作和高影响变更。仅供诊断，未授权执行。'])
    columns = [('id','披露键'), ('choice','取值意见'), ('evidence','依据与反证'),
               ('locator','定位'), ('effective','可用边界'), ('verified','本次核实'), ('gap','待查')]
    _page(folder, 'pit', '财务 PIT 取证复核', '对照原始披露与同版候选。点击展开算式、证据限制和可用日期。原件链接仅用于联网复查。',
          {'涉及公司':len({r['company'] for r in pit}), '复核字段':len(pit), '仍待核销':sum(r['status'] != 'accepted' for r in pit)},
          dict(Counter(str(r['choice']).split('。')[0][:2] if str(r['choice']).startswith('首选') else
                       str(r['choice']).split('。')[0] for r in pit)), '本轮取证意见', [
              _card(str(r['period']), f"{r['company']} · {str(r['field']).upper()}", str(r['status']),
                    [(k,str(r[f])) for f,k in columns], str(r['url'])) for r in pit], [
              '按证券、报告期、字段与披露版本整理。已补充的字段仍须检查实际可用边界和下游验收。',
              '暂用值仍有争议。优先对照同一披露版本的原始行，自算只用于排查。存在多解时保留分歧，不把后来披露的数值提前生效。'])
    by_id = {r['id']: r for r in cases}
    notes = cast(list[str], _read(root, 'evaluation_notes.json'))
    _page(folder, 'evaluation', '首轮诊断盲测', '从首批 40 案按记录日期取最后 8 案。下方文字保留当时的筛选和待补证快照，案例覆盖统计按现库更新。',
          {'盲测题':stats['n'], 'A 组分类命中':stats['a'], 'B 组分类命中':stats['b'], '筛选命中案例':stats['matched']},
          {'A 无经验':stats['a'], 'B 有经验':stats['b'],
           **{k: stats[v] for k,v in [('Sol medium','sol'), ('Astra high','astra')] if v in stats},
           '样本总量':stats['n']}, '主要分流类别命中数', [
              _card(str(r['id']), str(by_id[r['id']]['title']), str(r['expected']),
                    [('症状',str(r['q'])),('A 组摘要',str(r['a'])),('B 组摘要',str(r['b'])),
                     ('Sol / medium',str(r.get('sol',''))),('Astra / high',str(r.get('astra',''))),
                     ('历史对照',str(by_id[r['id']]['cause'])),('复核',str(r['note']))]) for r in answers], [
              f"已整理 {len(cases)} 案中有 {stats['matched']} 案至少一条对话被筛中。含图案例命中 {stats['image_hits']}/{stats['images']}，不代表全库召回率。",
              'A、B 用 Sol / high，另两组使用与 B 相同的早期摘要，只测首要分流类别。题干为人工摘编，单次小样本，不代表修复成功率。未运行任何历史任务。', *notes])


def run(command: str) -> int:
    """Re-score frozen labels locally, without requesting new model calls."""
    store = KnowledgeStore.local()
    root = store.root
    with store.writing():
        cases = read_jsonl(root / 'cases.jsonl')
        answers = objects(_read(root, 'blind.json'))
        stats = _score(cases, answers, read_jsonl(root / 'candidates.jsonl'))
        retest = root / 'retest'
        rows: list[_Record] = []
        if (retest / 'questions.jsonl').exists():
            rows, scores = score_routes(retest)
            stats.update(scores)
        store.write_receipt('evaluation', stats)
        if command == 'report':
            pit = objects(_read(root, 'pit.json'))
            if not pit:
                raise ValueError('PIT review evidence is missing')
            review = read_jsonl(root / 'review.jsonl')
            _snapshot(root, {'case': cases, 'pit': pit, 'blind': answers, 'triage': read_jsonl(root / 'triage.jsonl'),
                             'review': review, 'retest': rows})
            folder = PATH.rslt_custom / 'debug_knowledge'
            _publish(root, folder, cases, pit, answers, stats)
            if review:
                _review_page(folder, review, cases)
            if rows:
                _retest_page(folder, rows, stats, cast(list[str], _read(retest, 'notes.json')))
    Logger.stdout(json.dumps(stats, ensure_ascii=False))
    return 0
