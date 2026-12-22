"""Identify historical incidents from short, scrubbed public conversation excerpts."""
from __future__ import annotations

import re
from typing import TypedDict

__all__ = ['Candidate', 'is_daily_answer', 'screen_turn', 'scrub']


class Candidate(TypedDict):
    id: str
    date: str
    user: str
    answer: str
    first: str
    image: bool
    source: str
    signal: list[str]
    category: str
    score: int


_SECRET = re.compile(
    r'(?im)^.*(?:\.secret/|\bauthorization\s*:|\bbearer\s+[A-Za-z0-9._-]+|'
    r'(?:token|secret|password|passwd|api[_ -]?key|密码|密钥|口令)\s*[:=]|'
    r'-----BEGIN [^-\n]*PRIVATE KEY-----).*$'
)
_PRIVATE_KEY = re.compile(
    r'-----BEGIN [^-\n]*PRIVATE KEY-----.*?(?:-----END [^-\n]*PRIVATE KEY-----|\Z)', re.S,
)
_INLINE_PRIVATE = re.compile(
    r'\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9_]{12,}|'
    r'AKIA[A-Z0-9]{16})\b|https?://[^/\s:@]+:[^/@\s]+@[^/\s]+|'
    r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
)
_LOCAL_PATH = re.compile(
    r'(?<![\w:/])(?:~/(?:[^\s`<>"|,)\]}]+)|'
    r'/(?:Users|home|root|private|tmp|var|Volumes|opt|mnt)/[^\s`<>"|,)\]}]+)',
)
_APPSHOT = re.compile(r'(?is)<appshot\b.*?(?:</appshot>|\Z)')
_IMAGE_DATA = re.compile(r'data:image/[^;\s]+;base64,[A-Za-z0-9+/=\r\n]+', re.I)
_CONTROL = re.compile(r'[\x00-\x08\x0b-\x1f\x7f\u202a-\u202e\u2066-\u2069]')
_WRAPPER = re.compile(
    r'(?is)^\s*(?:#\s*AGENTS\.md instructions|<environment_context>|'
    r'<user_instructions>|<system-reminder>|(?:#\s*)?Context from my IDE setup:|'
    r'#\s*(?:Files|Applications) mentioned by the user:)',
)
_REQUEST = re.compile(r'(?im)^##\s*(?:My request(?: for Codex)?|User request):\s*')
_ENVIRONMENT = re.compile(r'(?is)<environment_context>.*?(?:</environment_context>|\Z)')
_META = re.compile(r'盲测|历史(?:对话|会话).{0,10}(?:筛选|盘点|提炼)|排错知识库|debug.knowledge')
_REVIEW = re.compile(
    r'(?i)^\s*(?:/review(?:-security|-bugbot)?\b|\$review\b|'
    r'.{0,12}(?:代码审查|全面审查|帮我审查|请审查|发起审查|再审查|review (?:the |this |my )))'
)
_SYNTHETIC = re.compile(
    r'(?:审查|review).{0,24}(?:构造|模拟|假设|注入|回归用例)|'
    r'(?:构造|模拟|假设|注入).{0,24}(?:反例|故障|异常|失败|复现)', re.I,
)
_HARDENING = re.compile(
    r'预防性|防止将来|为了防止|以防万一|顺带加固|独立加固|仅做加固|潜在风险|'
    r'(?i:proof.of.concept|security hardening|preventative|hypothetical)',
)
_EXCEPTION = re.compile(
    r'(?i)\b(?:Traceback|AssertionError|[A-Za-z]+(?:Error|Exception)|'
    r'SIG(?:KILL|TERM|SEGV)|HTTP (?:429|50[0-9])|'
    r'killed (?:by|the (?:app|process))|systemd-oomd|out of memory|timed? out|'
    r'exit(?:ed)? (?:code|status) [1-9][0-9]*|'
    r'failed with|failed to (?:start|open|load|connect|run)|'
    r'File not found|permission denied|connection refused|database is locked)\b',
)
_SYMPTOM = re.compile(
    r'报错|超时|崩溃|挂了|卡(?:住|死|在)|宕机|断线|中断|不一致|'
    r'会话过期|(?:还是|再次|仍然|连续|全部|多次)失败|多算(?:了)?(?:换手|成本)|'
    r'性能回归|缺少.{0,14}(?:文件|产物|回执|可用|记录)|返回码\s*[:：]?\s*`?[1-9]\d*\b|'
    r'返回(?:了|码)?\s*`?(?:404|500|502|503|504)\b|被(?:拆成|误判|重复执行)|'
    r'(?:同一次|同一个).{0,16}(?:两张卡|两份日志|重复)|'
    r'(?:命令|选项|参数|接口).{0,6}(?:有误|被拒绝)|(?:短缺|丢失|缺失|算错)了|'
    r'(?:发送|保存|加载|读取).{0,6}(?:为何|为什么|怎么|直接|全部)失败|'
    r'一直(?:没|不|在)|没有(?:运行|启动|收到|写入|发送|生成|更新|触发|进度|结束|退出|完成)|'
    r'没(?:有)?(?:收到|启动|触发|发送|写入|跑完|跑起来|成功)|'
    r'无法(?:打开|加载|启动|登录|访问|完成|连接|同步|更新|下载|运行|写入|解锁|退出)|'
    r'(?:日更|更新|下载|同步|训练|安装|部署|备份|拉取|推送|启动|调度|写入|读取|'
    r'任务|归档|校验|运行|恢复|构建|导入|登录|传输|连接|发送|校验|退出|回放|补抓|挂载)失败|'
    r'(?:分区|数据|文件|产物|回执|日志|信号|财务字段|目录|交易日|预测|配置|记录|快照)'
    r'(?:缺失|不见了|丢失|没变化|重复|错位|被覆盖|为空|不完整|过期|损坏)|'
    r'(?:结果|状态|数值|日期|时间戳|净值|收益|预测|持仓|报告值)(?:不对|有误|异常|全为|为空|错误)|'
    r'显示.{0,20}(?:实际|却|仍然)|(?:为什么|为何|怎么).{0,16}(?:还在运行|没停|没发|空的|对不上)|'
    r'(?i:stack trace|stuck on|never finished|did not finish|silently failed|null result)',
)
_ACTUAL = re.compile(
    r'刚才|现在|今天|昨天|昨晚|当前|这次|这轮|仍然|又一次|又.{0,8}(?:失败|报错|卡住)|'
    r'(?:核对|检查|确认|查明|日志显).{0,20}(?:失败|异常|中断|被杀|卡住|未完成)|'
    r'根因(?:是|为)|原因(?:是|在于|已确认)|错误原因|故障复盘|已(?:修复|恢复|补跑|回滚)|'
    r'(?i:root cause|confirmed|observed|recovered)',
)
_BUSINESS = re.compile(
    r'日更|公告|交易所|财务|披露|PIT\b|报告期|补丁数据|行情|分钟线|K线|因子|组合|'
    r'模型训练|训练任务|训练失败|worklist|DataBlock|历史回补|历史数据|'
    r'回测|策略|生产数据|预测值|(?i:financial|training|trade calendar|backtest)',
)
_OPERATIONS = re.compile(
    r'服务器|看门狗|Watchdog|launchd|systemd|任务中心|Task Center|排程|调度|进程|'
    r'锁|租约|回执|服务|同步|备份|安装|部署|磁盘|挂载|升级|邮件|远程|SSH|'
    r'Git(?: Pull)?|CI|GitHub|目录|(?:[Ll]og|日志)|升级|监控|控制台|'
    r'Syncthing|TensorBoard|浏览器|SMTP|systemd-oomd|存储报告|'
    r'(?i:backup|scheduler|permission|disk space|runner|install|upgrade)',
)
_SCREENSHOT = re.compile(r'截图|图中|图上|这个图|图片|screenshot|image shows', re.I)
_DAILY = re.compile(r'Learndl (?:日检|日报交接)')


def scrub(text: str) -> str:
    """Strip injected context and common credential formats from a public text block."""
    if _WRAPPER.match(text):
        request = _REQUEST.search(text)
        if request is None:
            return ''
        text = text[request.end():]
    text = _ENVIRONMENT.sub('', text)
    text = _APPSHOT.sub('', text)
    text = _IMAGE_DATA.sub('[已省略图片]', text)
    text = _PRIVATE_KEY.sub('[已省略]', text)
    text = _SECRET.sub('[已省略]', text)
    text = _INLINE_PRIVATE.sub('[已省略]', text)
    text = _LOCAL_PATH.sub('[本机路径]', text)
    return _CONTROL.sub('', text).strip()


def is_daily_answer(answer: str) -> bool:
    """Recognize the established Learndl automation report heading."""
    return _DAILY.search(answer[:120]) is not None


def _clip(text: str, size: int) -> str:
    return text[:size].strip()


def _late_incident(answer: str) -> str:
    tail = answer[480:]
    match = _SYMPTOM.search(tail) or _EXCEPTION.search(tail)
    if match is None:
        return ''
    return tail[max(0, match.start() - 42):match.end() + 110].strip()


def screen_turn(
    *, key: str, date: str, user: str, first: str, answer: str, image: bool, source: str,
) -> tuple[Candidate | None, str]:
    """Keep one excerpt for a credible incident or a reason for an index-only record."""
    opening = answer[:480]
    first = _clip(first, 180)
    late = _late_incident(answer)
    if _META.search(user):
        return None, 'knowledge-work'
    daily_report = is_daily_answer(answer)
    if not daily_report and (_REVIEW.search(user) or _HARDENING.search(user) or _SYNTHETIC.search(user)):
        return None, 'review-or-hardening'
    response = f'{first}\n{opening}'
    signals: list[str] = []
    if _SYMPTOM.search(user):
        signals.append('user-symptom')
    if _EXCEPTION.search(user):
        signals.append('user-error')
    if _SYMPTOM.search(response) or _EXCEPTION.search(response):
        signals.append('reply-symptom')
    if late:
        signals.append('later-symptom')
    if _ACTUAL.search(user + '\n' + response):
        signals.append('observed')
    if image:
        signals.append('image')
    if daily_report:
        signals.append('daily-report')
    has_user_signal = 'user-symptom' in signals or 'user-error' in signals
    has_reply_signal = 'reply-symptom' in signals or 'later-symptom' in signals
    concrete_repair = bool(
        re.search(r'错(?:误|了)|缺失|修复|为什么|为何', user[:480])
        and re.search(r'原因(?:是|在于)|算错|已修复|实际|实测', opening)
    )
    if not has_user_signal and not (
        has_reply_signal and (
            image or daily_report or concrete_repair or (_ACTUAL.search(user) and _ACTUAL.search(response))
        )
    ):
        return None, 'low-signal'
    domain_text = f'{user}\n{response}\n{late}'
    if _BUSINESS.search(domain_text):
        category = 'business'
    elif _OPERATIONS.search(domain_text):
        category = 'operations'
    else:
        return None, 'missing-domain'
    score = 4 * int(has_user_signal) + 3 * int(has_reply_signal) + 2 * int(image)
    score += int('observed' in signals) + int('user-error' in signals)
    if image and not has_user_signal and not (_SCREENSHOT.search(domain_text) or len(user) < 70):
        score -= 1
    excerpt = opening
    if late and not _SYMPTOM.search(opening) and not _EXCEPTION.search(opening):
        excerpt = f'{_clip(opening, 295)}\n…\n{late}'
    return Candidate(
        id=key, date=date, user=_clip(user, 480), answer=_clip(excerpt, 480), first=first,
        image=image, source=source, signal=signals, category=category, score=score,
    ), 'candidate'
