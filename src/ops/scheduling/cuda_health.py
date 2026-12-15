"""Observe CUDA driver availability and deliver ordered Watchdog incident notices."""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from typing import Literal
from uuid import uuid4

from src.proj import MACHINE
from .auxiliary import queue

__all__ = ['observe', 'deliver', 'require_training_cuda']

_PROBE = """
import sys
import torch
if not torch.backends.cuda.is_built():
    sys.exit('PyTorch was built without CUDA')
try:
    torch.cuda.init()
except RuntimeError as exc:
    sys.stderr.write(str(exc))
    sys.exit(42)
"""
_RECOVERY = """先保存 nvidia-smi -q 和内核日志中的 NVRM/Xid 信息。
以下步骤由管理员手动执行。若只有单个任务异常，可先重启任务。
1. 若 nvidia-smi -q 显示 GPU Recovery Action 为 Reset，且硬件与拓扑支持单卡复位，
   先结束占用目标卡的计算、图形和监控进程。用 nvidia-smi -L 核对目标卡，
   例如目标为 0 号卡时执行：
   sudo nvidia-smi --gpu-reset -i 0
   部分 NVLink/NVSwitch 拓扑要求一组 GPU 一起复位。复位后用新进程验证 CUDA 运算。
2. 若驱动要求 Reboot，或复位不可用、未能恢复且整机 CUDA 仍持续失效，
   先停止或迁移受影响的任务，再重启服务器并复查 CUDA。
3. 仅当重启后仍异常、确认是驱动问题且该 Ubuntu 主机适用 535 驱动时，
再考虑旧方案。先核对 apt 将移除的软件包，在维护窗口执行：
sudo apt purge 'nvidia-*'
sudo apt install nvidia-driver-535
sudo reboot"""


def _probe() -> tuple[bool | None, str]:
    try:
        result = subprocess.run([sys.executable, '-c', _PROBE], capture_output=True,
                                text=True, errors='replace', timeout=20, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, str(exc)
    if result.returncode == 0:
        return True, ''
    detail = result.stderr.strip()[-2000:] or f'Probe exited with status {result.returncode}'
    return (False if result.returncode == 42 else None), detail


def require_training_cuda() -> None:
    """Check a fresh CUDA context before starting training on a CUDA server."""
    if MACHINE.cuda_server:
        from src.proj.util.script.result import TrainingCudaUnavailable
        available, detail = _probe()
        if available is not True:
            reason = 'CUDA unavailable' if available is False else 'CUDA probe unavailable'
            raise TrainingCudaUnavailable(f'{reason} on {MACHINE.name}: {detail}')


def _transition(db, table: Literal['cuda_events', 'cuda_probe_events'], failed: bool, detail: str) -> None:
    previous = db.execute(f'SELECT failed FROM {table} ORDER BY rowid DESC LIMIT 1').fetchone()
    if bool(previous and previous[0]) != failed:
        db.execute(f'INSERT INTO {table}(id,failed,detail,observed) VALUES (?,?,?,?)',
                   (uuid4().hex, failed, detail, datetime.now().astimezone().isoformat(timespec='microseconds')))


def _on_idle_cuda_failure() -> None:
    """Reserved for future handling of a CUDA failure while the task center is idle."""
    pass


def observe() -> dict[str, object]:
    if not MACHINE.cuda_server:
        return {'status': 'not a CUDA server'}
    available, detail = _probe()
    with queue() as db:
        db.execute('BEGIN IMMEDIATE')
        _transition(db, 'cuda_probe_events', available is None, detail)
        if available is not None:
            _transition(db, 'cuda_events', not available, detail)
    stats: dict[str, object] = {'available': available, 'detail': detail}
    if available is False:
        from .autofix import recorded_task_blocker
        idle = recorded_task_blocker() is None
        stats['task_center_idle'] = idle
        if idle:
            _on_idle_cuda_failure()
    return stats


def deliver(sender) -> bool:
    with queue() as db:
        events = db.execute("""
            SELECT rowid AS seq, 0 AS manual, id, failed, detail, observed FROM cuda_events WHERE sent=0
            UNION ALL
            SELECT e.rowid, 1, m.id, 1, m.detail, m.observed FROM cuda_manual_notices m
            JOIN cuda_events e ON e.id=m.id WHERE m.sent=0
            UNION ALL
            SELECT rowid, 2, id, failed, detail, observed FROM cuda_probe_events WHERE sent=0
            ORDER BY observed, seq, manual
        """).fetchall()
    for _, manual, key, failed, detail, observed in events:
        if manual == 2:
            status = 'probe unavailable' if failed else 'probe restored'
            message = detail if failed else 'Watchdog 已恢复 CUDA 探测。'
        elif manual:
            status = 'Manual intervention required'
            message = detail
        elif failed:
            status = 'Failed'
            message = f'{detail}\n\n{_RECOVERY}'
        else:
            status = 'Recovered'
            message = 'Watchdog 已确认新进程可以再次初始化 CUDA。'
        title = f'[{MACHINE.name}] Server CUDA {status}'
        delivery_id = 'cuda:' + key + {0: '', 1: '-manual', 2: '-probe'}[manual]
        if not sender(title, f'{title}\n{observed}\n{message}', recipient='mengkjin@163.com',
                      queue_on_failure=False, delivery_id=delivery_id):
            return False
        with queue() as db:
            if manual == 2:
                db.execute('UPDATE cuda_probe_events SET sent=1 WHERE id=?', (key,))
            elif manual:
                db.execute('UPDATE cuda_manual_notices SET sent=1 WHERE id=?', (key,))
            else:
                db.execute('UPDATE cuda_events SET sent=1 WHERE id=?', (key,))
    return True
