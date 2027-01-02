"""Server-only daily adjustment trials, open evidence and retained task-mail handoff."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from typing import TypedDict

from src.data.util.prices.quality import Finding, inspect_date
from src.data.util.prices.trial import price_trials, save_trial
from src.proj import CALENDAR, DB, Logger, MACHINE, PATH, Proj
from src.proj.db.io.output_lock import output_lock
from src.shared.file_ops import atomic_bytes, atomic_json, file_sha256

from .factor_review import _folder, _listing, _trigger, review_history

__all__ = ['daily_adjustments']


class _Watch(TypedDict):
    day: int
    alert: Finding
    cursor: int


class _State(TypedDict):
    cases: dict[str, dict]
    pending: list[dict]
    mail: dict[str, dict]
    watch: dict[str, _Watch]
    retry: dict[str, int]
    chain: int


def _record(state: _State, target: int, key: str, event: dict | None) -> None:
    previous = state['cases'].get(key)
    if not event:
        if previous is None:
            return
        state['cases'].pop(key)
        state['pending'].append(dict(key=key, observed=target, status='原日期复查已通过', prior=previous))
        return
    if previous and previous['detail'] == event:
        return
    first = previous['first'] if previous else target
    state['cases'][key] = dict(first=first, detail=event)
    state['pending'].append(dict(key=key, first=first, observed=target,
                                 status='更新' if previous else '新增', detail=event))


def _prices(root: Path, target: int, findings: dict[int, list[Finding]], failures: dict[int, list[str]],
            state: _State) -> None:
    days = set(findings)
    for day, errors in failures.items():
        if any(error.startswith('adjprice/') for error in errors):
            days.update(map(int, CALENDAR.trailing(day, 2)))
    if state['chain'] and state['chain'] < target:
        days.add(state['chain'])
    for rows in findings.values():
        for row in rows:
            check = row.get('return_check')
            if check and check['signal'] == 'adjprice_mismatch' and row['previous_date']:
                days.add(row['previous_date'])
    for trial in price_trials(days, target):
        key = f'prices/{trial.date}'
        if trial.error == 'manual_long_chain':
            state['chain'] = 0
            _record(state, target, key, dict(date=trial.date, status='连续差异超过二十日，改为人工审查'))
            continue
        if trial.error:
            failures.setdefault(trial.date, []).append('trial/' + trial.error)
            continue
        if trial.delta.empty:
            if trial.date >= state['chain']:
                state['chain'] = 0
            _record(state, target, key, None)
            continue
        if not state['chain'] or trial.date < state['chain']:
            state['chain'] = trial.date
        name = save_trial(root / 'prices' / str(trial.date), trial.delta)
        _record(state, target, key, dict(
            date=trial.date, status='已存五价存在差异，已隔离补算，待核原报及前序',
            rows=len(trial.delta), sample=[int(s) for s in trial.delta.secid.head(12)],
            operations={str(k): int(v) for k, v in trial.delta.operation.value_counts().items()},
            evidence=f'daily/prices/{trial.date}/{name}'))


def _quotes(target: int, findings: dict[int, list[Finding]], failures: dict[int, list[str]], state: _State) -> None:
    for day, rows in findings.items():
        seen: set[str] = set()
        for row in rows:
            sid = row['secid']
            key = f'quote/{day}/{sid}'
            seen.add(key)
            check = row.get('return_check')
            gap = check['deviation_pp'] if check else None
            projected = check['projected_return'] if check else None
            reported = check['reported_return'] if check else None
            projected_gap = None if projected is None or reported is None else 100 * (projected - reported)
            _record(state, target, key, dict(date=day, secid=sid, raw=row['raw'], reason=row['reason'],
                                            gap_pp=gap, projected_gap_pp=projected_gap, alert=row,
                                            status='待核原报、权益及上市身份'))
            if _trigger(row):
                watch = state['watch'].get(key)
                prior = state['cases'].get('history/' + key)
                if ((not watch or watch['alert'] != row)
                        and (not prior or prior['detail'].get('alert') != row or prior['detail'].get('waiting'))):
                    state['watch'][key] = _Watch(day=day, alert=row, cursor=day)
        if day not in failures:
            for key in list(state['cases']):
                if key.startswith(f'quote/{day}/') and key not in seen:
                    _record(state, target, key, None)


def _successor(watch: _Watch, target: int, summary: dict) -> dict | None:
    """Compare the candidate exit to the next actual published quote, without extrapolating its factor."""
    sid = watch['alert']['secid']
    for value in CALENDAR.range(watch['cursor'], target, until_today=False):
        day = int(value)
        if day <= watch['cursor']:
            continue
        frame = DB.load('trade', 'day', day, missing_ok=False, vb_level='never')
        if frame.empty:
            raise ValueError('Empty successor partition')
        match = frame.loc[frame.secid.eq(sid)]
        if match.empty:
            watch['cursor'] = day
            continue
        if len(match) != 1 or _listing(sid, day) != summary['listing']:
            return dict(date=day, status='上市期或映射不一致，禁止衔接')
        if not (match.status.eq(1).all() and match.volume.gt(0).all()):
            watch['cursor'] = day
            continue
        # The fresh candidate remains the last anchor when the next raw factor is missing.
        factor = float(match.adjfactor.fillna(summary['last_fresh_factor']).item())
        price = float(match.close.item()) * factor
        reported = float(match.pctchange.item())
        if not isfinite(price) or price <= 0 or not isfinite(reported) or not summary['last_fresh_close']:
            raise ValueError('Invalid successor quote')
        gap = 100 * (price / summary['last_fresh_close'] - 1) - reported
        return dict(date=day, status='后继实报仅供核对，停复牌或换码需另审', gap_pp=gap,
                    factor_carried=bool(match.adjfactor.isna().item()),
                    intervening_sessions=len(CALENDAR.range(watch['day'], day, until_today=False)) - 2)
    return None


def _history(root: Path, target: int, state: _State) -> None:
    for key, watch in list(state['watch'].items()):
        day, alert = watch['day'], watch['alert']
        if day > target:
            continue
        sid = alert['secid']
        info: dict = dict(date=day, secid=sid, alert=alert, waiting=True, status='限速续查中')
        try:
            folder = _folder(root, day, alert)
            failed = root / 'incomplete' / f'{day}-{sid}.json'
            path = folder / 'summary.json'
            if path.exists():
                summary = json.loads(path.read_bytes())
                if (summary['alert'] != alert or summary['through'] != day
                        or file_sha256(folder / 'comparison.csv') != summary['sha256']):
                    raise ValueError('Stale history comparison')
                info.update(summary, evidence=str(path.relative_to(root.parent)))
                name = summary.get('trial')
                if summary['pattern'] == 'incomplete' or not name:
                    info.update(status='历史覆盖不全，待人工查证', waiting=False)
                elif Path(name).name != name or file_sha256(folder / name) + '.csv' != name:
                    raise ValueError('Changed candidate prices')
                else:
                    successor = _successor(watch, target, summary)
                    info.update(successor=successor, waiting=successor is None, status='已隔离试算，待后继实报' if
                                successor is None else '已复核后继，仍待人工核准')
                    if successor is not None and ('gap_pp' not in successor or abs(successor['gap_pp']) > .1 + 1e-10):
                        info.update(status='后继实报无法衔接，待人工核查')
                    if summary['new_deviations']:
                        info.update(status='整段换版在别处引入新偏差，禁止直接采用')
                    elif abs(summary['fresh_gap_pp']) > .1 + 1e-10:
                        info.update(status='整段试算仍有收益偏差，待核')
            elif failed.exists() and json.loads(failed.read_bytes())['alert'] == alert:
                info.update(status='已连续失败三次，待人工查证', waiting=False)
        except Exception as exc:
            info.update(status='历史试算或衔接核验失败，待重试', error=type(exc).__name__)
        if not info['waiting']:
            del state['watch'][key]
        elif len(CALENDAR.range(day, target, until_today=False)) >= 3:
            info['overdue'] = True
        _record(state, target, 'history/' + key, info)


def _acknowledge(state: _State, retained: Callable[[str, str], bool]) -> None:
    for digest, handoff in list(state['mail'].items()):
        try:
            delivered = retained(handoff['id'], digest)
        except (OSError, ValueError, KeyError) as exc:
            # Do not duplicate a possibly delivered message or block newer changes.
            Logger.warning(f'Adjfactor mail evidence unavailable ({type(exc).__name__})', vb_level=0)
            Logger.conclude('复权日报上次邮件凭据异常，保留待补明细并继续检查。', level='warning')
            continue
        if not delivered:
            state['pending'].extend(handoff['events'])
        del state['mail'][digest]


_REASONS = {
    'adjprice_mismatch': '已存复权价与推算不一致', 'factor_discontinuity': '有效因子衔接异常',
    'return_deviation': '复权收益偏离', 'return_input_missing': '收益输入缺失',
    'quote_mismatch': '日表收益和前收不符', 'price_limit_breach': '超过当日涨跌停价',
    'missing': '因子缺失', 'invalid': '因子无效', 'reset_to_one': '因子回到 1',
    'missing_on_action': '除权日缺因子', 'delayed_adjustment': '除权后未调',
    'action_mismatch': '权益衔接异常', 'reference_mismatch': '前收衔接异常',
    'scale_break': '基准跳变', 'cluster': '集中跳变', 'limit_unavailable': '无可用限价',
    'possible_catchup': '疑似补调', 'possible_recovery': '疑似恢复',
}


def _headline(event: dict) -> str:
    detail = event.get('detail') or event['prior']['detail']
    label = {'prices': '五价', 'check': '检查', 'quote': '行情', 'history': '历史复核'}
    title = label[event['key'].split('/')[0]]
    symbol = f" {detail['secid']:06d}" if 'secid' in detail else ''
    return f"{event['status']} {detail.get('date', '')}{symbol} {title}"


def _priority(event: dict) -> tuple[int, float]:
    detail = event.get('detail', {})
    gap = max(abs(detail.get(key) or 0.) for key in ('gap_pp', 'projected_gap_pp', 'fresh_gap_pp'))
    return (int(bool(detail.get('new_deviations') or detail.get('errors') or detail.get('error'))), gap)


def _attach(root: Path, target: int, state: _State, notification_id: str | None) -> None:
    if not state['pending']:
        return
    events = state['pending']
    waiting = len(state['watch'])
    lines = []
    for event in sorted(events, key=_priority, reverse=True):
        detail = event.get('detail', {})
        text = _headline(event) + ' ' + detail.get('status', '')
        if detail.get('overdue'):
            text += ' 已等待至少两个交易日'
        reason = detail.get('reason')
        if isinstance(reason, str):
            text += ' ' + _REASONS.get(reason, reason)
        for field, label in [('gap_pp', '已存'), ('projected_gap_pp', '推算'), ('only_last_gap_pp', '仅改当天'),
                             ('fresh_gap_pp', '整段试算')]:
            if detail.get(field) is not None:
                text += f" {label}偏差 {detail[field]:+.5f} 个百分点"
        if detail.get('new_deviations'):
            text += f" 新增偏差 {detail['new_deviations']} 处"
        if detail.get('historical_rows'):
            text += f" 历史变化 {detail['first']}～{detail['last']} 共 {detail['historical_rows']} 笔"
        if (detail.get('successor') or {}).get('gap_pp') is not None:
            text += f" 后继偏差 {detail['successor']['gap_pp']:+.5f} 个百分点"
        if detail.get('alert', {}).get('return_check'):
            check = detail['alert']['return_check']
            for field, label in [('reported_return', '日表'), ('published_return', '已存收益')]:
                if check[field] is not None:
                    text += f" {label} {check[field]:+.4%}"
        if detail.get('sample'):
            text += f" {detail['rows']} 行，例如 " + ', '.join(f'{s:06d}' for s in detail['sample'][:5])
        if detail.get('errors'):
            text += ' ' + ', '.join(detail['errors'])
        lines.append(text.rstrip())
    report = dict(day=target, summary='复权日检与隔离补算，未写生产，未触发下游，持仓交集未核',
                  changes=lines, events=events, outstanding=len(state['cases']), waiting=waiting,
                  oldest_waiting=min((w['day'] for w in state['watch'].values()), default=None))
    raw = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2).encode()
    digest = sha256(raw).hexdigest()
    attachment = root / 'reports' / str(target) / f'{digest}.json'
    atomic_bytes(attachment, raw)
    if notification_id:
        state['mail'][digest] = dict(id=notification_id, events=events)
        state['pending'] = []
        atomic_json(root / 'state.json', state)
    Proj.email_attachments.append(attachment, filename=f'adjfactor-daily-{target}.json')
    Logger.conclude(f'复权日检 {target} 有 {len(events)} 条变化，{waiting} 项待续查。仅隔离试算。'
                    + ' / '.join(lines[:4]), level='warning')


def daily_adjustments(target: int, findings: dict[int, list[Finding]], *, failures: dict[int, list[str]],
                      notification_id: str | None, retained: Callable[[str, str], bool]) -> None:
    """Called after the server's core download, never by ad hoc reads or replay."""
    if not MACHINE.platform_server:
        return
    root = PATH.rslt_custom / 'adjfactor_governance' / 'daily'
    ledger = root / 'state.json'
    history = root.parent / 'factor_history'
    try:
        with output_lock(ledger):
            state: _State = (json.loads(ledger.read_bytes()) if ledger.exists() else
                             _State(cases={}, pending=[], mail={}, watch={}, retry={}, chain=0))
            before = json.dumps(state, sort_keys=True)
            _acknowledge(state, retained)
            for value in sorted(state['retry'])[:2]:
                day = int(value)
                if day <= target and day not in findings and day not in failures:
                    findings[day] = inspect_date(day, failures=failures)
            try:
                _prices(root, target, findings, failures, state)
            except Exception as exc:
                failures.setdefault(target, []).append('trial/' + type(exc).__name__)
            # Adopt requests from the previous history-only queue, including prior failures.
            # Keep a new observation of the same physical day ahead of the old request.
            for folder in ('pending', 'incomplete'):
                for path in (history / folder).glob('*.json'):
                    try:
                        request = json.loads(path.read_bytes())
                        day = int(request['day'])
                        alert: Finding = request['alert']
                        key = f"quote/{day}/{alert['secid']}"
                        if (day <= target and key not in state['watch'] and 'history/' + key not in state['cases']
                                and not any(r['secid'] == alert['secid'] for r in findings.get(day, []))):
                            state['watch'][key] = _Watch(day=day, alert=alert, cursor=day)
                    except (KeyError, OSError, TypeError, ValueError) as exc:
                        failures.setdefault(target, []).append('queue/' + type(exc).__name__)
            _quotes(target, findings, failures, state)
            for day in sorted(set(findings) | set(failures)):
                error = failures.get(day)
                if error:
                    state['retry'][str(day)] = state['retry'].get(str(day), 0) + 1
                    if state['retry'][str(day)] >= 3:
                        state['retry'].pop(str(day))
                        error.append('manual_review')
                else:
                    state['retry'].pop(str(day), None)
                _record(state, target, f'check/{day}', dict(date=day, status='检查或补算不完整', errors=error)
                        if error else None)
            staged = json.dumps(state, sort_keys=True)
            if before != staged:
                atomic_json(ledger, state)
            try:
                jobs = {day: list(rows) for day, rows in findings.items()}
                # If a process stopped after recording the alert but before queuing its
                # vendor check, recover from that same input without waiting for a new alert.
                for watch in state['watch'].values():
                    day = watch['day']
                    alert = watch['alert']
                    if not any(row['secid'] == alert['secid'] for row in jobs.get(day, [])):
                        jobs.setdefault(day, []).append(alert)
                review_history(target, jobs)
                _history(history, target, state)
                _record(state, target, 'history/check', None)
            except Exception as exc:
                _record(state, target, 'history/check', dict(status='历史查验未完成', error=type(exc).__name__))
            if staged != json.dumps(state, sort_keys=True):
                atomic_json(ledger, state)
            _attach(root, target, state, notification_id)
    except Exception as exc:
        Logger.warning(f'Adjfactor daily delivery deferred {target} ({type(exc).__name__})', vb_level=0)
        Logger.conclude(f'复权日检或日报待补交 {target} ({type(exc).__name__})', level='warning')
