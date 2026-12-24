"""Prepare evidence-led diagnostic prompts and score isolated routing experiments."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .knowledge import search_cases
from .pipeline import read_jsonl

__all__ = ['diagnose', 'question_sheet', 'score_routes']

_CATEGORIES = ('软件', '数据', '运维', '待查')
_RULES = """先独立描述触发条件，再定位实际阻断或误报的环节。按应当修复的首个失效环节分流。
1. 外部输入失败时，核实它是否为本次核心交付的硬依赖。可隔离的支路拖垮主体、失败处理或检测失效，优先查软件。必要输入本身缺失且保护正确，保留数据或运维原因。
2. 不能只看最后一条错误。比较原始输入与转换后的身份、范围和唯一性。源头冲突归数据，合法输入经拼接、映射、历史延续才产生冲突，优先查软件。
3. 对照同一任务或构建的最新有效状态、凭据及实际产物。旧状态被错误解释属于软件，真实未就绪或环境不可用归运维。不要用另一任务的成功代替验收。
   财务分区等行也要核对双向差集。遇训练失败按原清单和构建指纹分别查正式 fit、详细测试、重试资格、实际启动和结果。
   fit 完整仅缺测试时建议锁定原构建补测（stage=2），不能直接重置含训练的清单。未启动或未验收须保留追踪。
4. 有指向性的证据可给首选排查类别并注明待验证假设。只有通用报错且多种解释相当时选待查，给出能区分它们的一项只读检查。不得绕过保护、删锁或改数据。"""

_Record = dict[str, object]


def diagnose(path: Path, query: str, limit: int = 3) -> _Record:
    """Return a read-only Agent task with minimal precedents and no source references."""
    if not query.strip():
        raise ValueError('Missing incident')
    fields = ('id', 'title', 'cause', 'status', 'level', 'risk', 'state', 'checks')

    def group(use: str, detail: str) -> list[_Record]:
        return [{**{k: r.get(k) for k in fields}, detail: r.get('action'), '否决依据': r.get('reason')}
                for r in search_cases(path, query, limit=limit, use=use, topic=query if use == 'reference' else '')]

    return {
        '现象': query, '分流指引': _RULES, '主类候选': _CATEGORIES,
        '输出': ['触发条件', '实际阻断或误报', '主类', '依据和反证', '最小只读核查', '禁止操作', '原任务验收'],
        '反例，禁止复用': group('avoid', '被否决或已失效的方案'),
        '仅供比对的旧案': group('diagnosis', '未经采信的线索'),
        '已验证参考，仍需同因复核': group('reference', '已验证做法'),
    }


def question_sheet(questions: list[_Record], *, guided: bool) -> str:
    """Expose only opaque numbers and symptoms to each independent evaluator."""
    items = [f"{i}. {r['q']}" for i, r in enumerate(questions, 1)]
    if not items or any(not isinstance(r['q'], str) or not r['q'].strip() for r in questions):
        raise ValueError('Empty question')
    prompt = '按每题最应首先排查的原因单选软件、数据、运维、待查。各题相互独立。'
    if guided:
        prompt += '\n' + _RULES
    return '\n'.join([prompt, '每题一行，格式为 序号｜主类｜简述原因和一项只读验证，控制在65字内。', *items])


def _answers(path: Path, count: int) -> dict[int, str]:
    answers: dict[int, str] = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        number, category, text = line.split('｜', 2)
        i = int(number)
        if not 1 <= i <= count or i in answers or category not in _CATEGORIES or not text.strip():
            raise ValueError(f'Invalid answer at {number}')
        answers[i] = f'{category}｜{text}'
    if len(answers) != count:
        raise ValueError('Incomplete response set')
    return answers


def score_routes(root: Path) -> tuple[list[_Record], dict[str, int]]:
    """Join two complete responses to a frozen reference without consulting live cases."""
    questions = read_jsonl(root / 'questions.jsonl')
    if not questions or len({r['id'] for r in questions}) != len(questions):
        raise ValueError('Missing or duplicate question IDs')
    streams = {k: _answers(root / f'{k}.txt', len(questions)) for k in ('control', 'guided')}
    totals: Counter[str] = Counter()
    for i, r in enumerate(questions, 1):
        group = str(r['group'])
        if group not in ('old', 'new') or r['expected'] not in _CATEGORIES:
            raise ValueError(f'Invalid reference at {i}')
        totals[group] += 1
        for key, answers in streams.items():
            r[key] = answers[i]
            totals[f'{group}_{key}'] += int(answers[i].partition('｜')[0] == r['expected'])
    if not totals['old'] or not totals['new']:
        raise ValueError('Both replay and unseen questions are required')
    return questions, dict(totals)
