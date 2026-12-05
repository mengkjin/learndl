"""Compare approved installation targets with live host state."""
from __future__ import annotations

import difflib
import hashlib
import json
from pathlib import Path

from . import installer
from .install_impact import PROTOCOL, protected_sources, sources

__all__ = ['control_targets', 'control_differences', 'differences', 'render_changes', 'render_preview',
           'render_upgrade_summary']


def control_targets(plan, directory):
    from .autofix_store import state_dir

    from .backup_service import backup_targets

    control = state_dir()
    backups = backup_targets()
    if 'rollback_copies' in plan:
        worker = {control / name: plan['rollback_copies'][name] for name in
                  ('worker_bootstrap.py', 'policy.py', 'worker-settings.json')}
        return worker | {path: plan.get('rollback_backup_copies', {}).get(path.name) for path in backups}
    config = plan.get('config') or {}
    targets = {}
    if config.get('scheduler_version', 1) >= 2:
        targets[control / 'worker_bootstrap.py'] = Path(__file__).with_name('worker_bootstrap.py').read_bytes().hex()
        settings = {'root': str(installer.ROOT), 'runtime': str(directory)}
        targets[control / 'worker-settings.json'] = json.dumps(settings, sort_keys=True).encode().hex()
    if targets or config.get('watchdog', {}).get('jobs', {}).get('autofix', {}).get('enabled'):
        targets[control / 'policy.py'] = Path(__file__).with_name('autofix_sandbox.py').read_bytes().hex()
    if 'learndl-baidu-backup.service' in plan['units']:
        targets.update(backups)
    elif 'rollback_manifest' in plan:
        targets.update(dict.fromkeys(backups))
    return targets


def _control_value(path, *, normalize_settings):
    if path.is_symlink():
        return 'symlink'
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None
    if normalize_settings and path.name == 'worker-settings.json':
        try:
            content = json.dumps(json.loads(content), sort_keys=True).encode()
        except (ValueError, UnicodeError):
            pass
    return content.hex()


def control_differences(plan, directory):
    return {str(path): (actual, expected) for path, expected in control_targets(plan, directory).items()
            if (actual := _control_value(path, normalize_settings='rollback_copies' not in plan)) != expected}


def _digest(value):
    if value in (None, 'symlink'):
        return value
    return hashlib.sha256(bytes.fromhex(value)).hexdigest()


def differences(plan, directory, manifest, *, retired_units=()):
    """Read-only comparison used by planning, apply and the periodic checker."""
    changes = {}

    def compare(name, actual, expected, action):
        if actual != expected:
            changes[name] = {'actual': actual, 'expected': expected, 'action': action}

    config_path = directory / 'installed.json'
    installed = json.loads(config_path.read_text()) if config_path.exists() else None
    compare('installed.json', installed, plan['config'], 'publish_config')
    desktop = installer.desktop_path()
    compare('desktop-autostart', desktop.read_text() if desktop.exists() else None,
            plan.get('desktop_autostart'), 'install')
    units = plan['units']
    for name in sorted(set(units) | set(manifest.get('units', {})) | set(retired_units)):
        path = installer.UNIT_DIR / name
        compare(name, path.read_bytes().decode('utf-8') if path.exists() else None, units.get(name), 'install')
        if path.exists() and name in units and name.endswith('.timer'):
            compare(name + ' state', installer.timer_state(name),
                    plan.get('timer_states', {}).get(name) or {'ActiveState': 'active', 'UnitFileState': 'enabled'}, 'install')
    for path, (actual, expected) in control_differences(plan, directory).items():
        compare(path, _digest(actual), _digest(expected), 'repair_copy')
    if 'rollback_manifest' not in plan:
        compare('install_protocol', manifest.get('install_protocol'), PROTOCOL, 'verify_protocol')
        before = manifest.get('sources', {})
        after = sources()
        for name in sorted(protected_sources(before.keys() | after.keys())):
            compare(name, before.get(name), after.get(name), 'verify_protocol')
        if not any(change['action'] == 'install' for change in changes.values()):
            for name in sorted(set(manifest.get('units', {})) | set(units)):
                compare('manifest: ' + name, manifest.get('units', {}).get(name), units.get(name), 'record_installation')
            compare('manifest: desktop-autostart', manifest.get('desktop_autostart'), plan.get('desktop_autostart'),
                    'record_installation')
    conflicts = plan.get('conflicts') or plan.get('global_conflicts')
    if conflicts:
        compare('configuration-conflicts', conflicts, None, 'resolve_conflicts')
    return changes


def _render_change(name, before, after):
    if isinstance(before, str) and isinstance(after, str) and ('\n' in before or '\n' in after):
        return ''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                            fromfile='installed/' + name, tofile='desired/' + name))
    return (f'{json.dumps(before, ensure_ascii=False, sort_keys=True)} -> '
            f'{json.dumps(after, ensure_ascii=False, sort_keys=True)}')


def render_changes(changes):
    return {name: _render_change(name, change['actual'], change['expected']) for name, change in changes.items()}


def render_preview(plan):
    changes = plan['differences']
    if not changes:
        return 'Already up to date. No installation changes.'
    impact = plan['impact']
    scope = 'all' if impact['groups'] is None else ', '.join(impact['groups']) or 'none'
    lines = [f"Pending installation changes: {len(changes)}",
             f"Impact: {impact['mode']} (drain: {scope})", *impact['reasons']]
    for name, change in changes.items():
        before, after = change['actual'], change['expected']
        if isinstance(before, dict) and isinstance(after, dict):
            before, after = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + '\n'
                             for value in (before, after))
        lines.extend(('', f"{name} [{change['action']}]", _render_change(name, before, after).rstrip()))
    return '\n'.join(lines)


def render_upgrade_summary(plan: dict) -> str:
    """Summarize what the installer will change without dumping file contents."""
    impact = plan['impact']
    groups = impact['groups']
    if impact['mode'] != 'exclusive':
        admission = 'Can install while tasks are running.'
    elif groups is None:
        admission = 'Waits for all managed tasks to finish.'
    else:
        admission = 'Waits for tasks in these lanes: ' + ', '.join(groups) + '.'

    labels = {
        'publish_config': 'Publish scheduling configuration',
        'install': 'Update systemd units and related settings',
        'repair_copy': 'Refresh installed worker files',
        'verify_protocol': 'Verify Watchdog framework changes',
        'record_installation': 'Refresh installation records',
    }
    items: dict[str, list[str]] = {}
    for name, change in plan['differences'].items():
        action = change['action']
        if action == 'resolve_conflicts':
            continue
        before, after = change['actual'], change['expected']
        if action == 'publish_config' and isinstance(before, dict) and isinstance(after, dict):
            items.setdefault(action, []).extend(
                key for key in before.keys() | after.keys()
                if key not in before or key not in after or before[key] != after[key]
            )
            continue
        if action == 'repair_copy':
            name = Path(name).name
        items.setdefault(action, []).append(name)

    lines = ['Watchdog installation summary', f'  {admission}']
    for action, names in items.items():
        sample = ', '.join(sorted(names)[:3])
        if len(names) > 3:
            sample += f', +{len(names) - 3} more'
        lines.append(f"  - {labels.get(action, 'Apply installation changes')} ({sample})")
    conflicts = [message for messages in plan['conflicts'].values() for message in messages]
    conflicts.extend(plan['global_conflicts'])
    if conflicts:
        lines.append('  Resolve installation conflicts before continuing:')
        lines.extend(f'  - {message}' for message in conflicts[:3])
        if len(conflicts) > 3:
            lines.append(f'  - {len(conflicts) - 3} more conflicts')
    lines.append('  Full diff: bash runs/install_schedules.sh plan --diff')
    return '\n'.join(lines)
