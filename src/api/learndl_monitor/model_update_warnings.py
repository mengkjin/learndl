"""Read local and synchronized model dependency alerts for Project Console."""
from __future__ import annotations

import json

from src.automation.artifact_exchange.core import Config
from src.automation.artifact_exchange.share import RUNTIME_STATE
from src.automation.scheduling.model_dependency_state import FILENAME, read_health

from .warning import MonitorWarning, WarningField

__all__ = ['model_warnings']


def model_warnings() -> list[MonitorWarning]:
    config = Config.load()
    local = read_health()
    states = {config.source_host: local} if local else {}
    if config.enabled:
        for path in RUNTIME_STATE.root(config.shared_root).glob(f'*/{FILENAME}'):
            try:
                row = json.loads(path.read_text())
                states.setdefault(row['host'], row)
            except (FileNotFoundError, ValueError, KeyError):
                continue
    warnings = []
    for host, state in sorted(states.items()):
        origin = (host, host)
        if edges := state.get('cycle'):
            fields = [WarningField((edge['downstream'], edge['downstream']),
                                   f"{edge['upstream']} [{edge['source_build']}] → "
                                   f"{edge['downstream']} [{edge['downstream_build']}] "
                                   f"({', '.join(edge['expressions'])})") for edge in edges]
            warnings.append(MonitorWarning(f'model-cycle:{host}', ('自动模型更新已暂停', 'Automatic model updates paused'),
                                           origin, 'error', fields=fields, sampled_at=state.get('checked_at')))
        for item in state.get('drift', []):
            fields = [WarningField(('模型', 'Model'), f"{item['model']} [{item['build']}]")]
            for change in item['changes']:
                before = ', '.join(f"{x['reference']} · {x['date']} · {x['content'][:12]}" for x in change['before'])
                after = ', '.join(f"{x['reference']} · {x['date']} · {x['content'][:12]}" for x in change['after'])
                fields.append(WarningField((change['node'], change['node']), before + ' → ' + after))
            warnings.append(MonitorWarning(
                f"hidden-drift:{host}:{item['model']}",
                ('生产 hidden 输入变化，可继续运行，建议重训', 'Production hidden inputs changed. Retraining advised.'),
                origin, fields=fields, sampled_at=state.get('drift_checked_at')))
        for item in state.get('unknown', []):
            value = item.get('reason') or ', '.join(item.get('nodes', []))
            warnings.append(MonitorWarning(
                f"hidden-evidence:{host}:{item['model']}", ('历史来源待核验', 'Historical input evidence unavailable'),
                origin, 'info', fields=[WarningField((item['model'], item['model']), value)]))
    return warnings
