"""Shared member and destination rules for producing and receiving exchange manifests."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
import re
import zipfile

from src.shared.model_provenance import METADATA_PATHS, PROPERTY_FILE

from . import member_delta

__all__ = [
    'PAYLOAD', 'WEIGHTS', 'safe_path', 'validate_model_members', 'relative_path',
    'production_members', 'finished_report',
]

PAYLOAD = 'production'
WEIGHTS = {'state_dict.pt', 'boost_dict.pt', 'boost_head.pt'}


def safe_path(value):
    p = PurePosixPath(value)
    if (not value or p.is_absolute() or '..' in p.parts or '.' in value.split('/')
            or any(c in value for c in '\\:\x00') or any(ord(c) < 32 for c in value)
            or p.as_posix() != value):
        raise ValueError(f'Unsafe relative path: {value!r}')
    return p


def validate_model_members(manifest):
    for file in manifest['files']:
        relative = safe_path(file['path'])
        legacy_capture = relative.parent.as_posix() == 'run_logs/html' and relative.suffix == '.html'
        if not legacy_capture and (len(relative.parts) < 2 or relative.parts[0] not in (
                'configs', 'metadata', 'logs', 'results', 'html')):
            raise ValueError('Unsupported model build member')
        if relative.parts[0] == 'metadata' and (len(relative.parts) != 2 or relative.name not in METADATA_PATHS):
            raise ValueError('Unsupported model metadata')
        if any(part.startswith('.') for part in relative.parts):
            raise ValueError('Hidden model build member')
    if manifest.get('adopt_legacy') and not any(i['path'] in (PROPERTY_FILE, 'metadata/property.jsonl') for i in manifest['files']):
        raise ValueError('Historical adoption requires model properties')


def relative_path(name: str):
    """Allow only the concrete weight, prediction and portfolio file layouts."""
    path = safe_path(name)
    parts = path.parts
    if any(part.startswith('.') for part in parts):
        raise ValueError(f'Invalid production member: {name}')
    if len(parts) >= 5 and parts[0] == 'models' and parts[1] in ('nn', 'boost') and '@' in parts[2]:
        if (len(parts) == 8 and parts[3] == 'archive' and parts[4].isdigit()
                and re.fullmatch(r'\d{8}', parts[5]) and path.name in WEIGHTS):
            return path
        if (len(parts) == 5 and parts[3] == 'configs'
                and (path.name in {'model.yaml', 'schedule.yaml'} or re.fullmatch(r'algo\.[\w.-]+\.yaml', path.name))):
            return path
    if parts[:2] == ('data', 'Export'):
        if len(parts) == 6 and parts[2] == 'model_prediction':
            match = re.fullmatch(re.escape(parts[3]) + r'\.(\d{4})\d{4}\.feather', path.name)
            if match and parts[4] == match[1]:
                return path
        if len(parts) == 5 and parts[2] in ('trading_portfolio', 'factor_model_port'):
            if re.fullmatch(re.escape(parts[3]) + r'\.\d{8}\.feather', path.name):
                return path
        if len(parts) == 5 and parts[2] == 'factor_model_account' and path.suffix == '.tar':
            return path
    if parts[:2] == ('results', 'trade'):
        if len(parts) == 4 and parts[2] == 'trading_ports' and re.fullmatch(r'trading_ports\.\d{8}\.csv', path.name):
            return path
        if len(parts) == 5 and parts[2] in ('tracking', 'backtest'):
            if path.name in ('account.tar', f'{parts[3]}_analytic_data.xlsx', f'{parts[3]}_analytic_plot.pdf'):
                return path
        if len(parts) == 6 and parts[2] == 'backtest' and parts[4] == 'portfolio':
            if re.fullmatch(re.escape(parts[3]) + r'\.\d{8}\.feather', path.name):
                return path
    raise ValueError(f'Invalid production member: {name}')


def production_members(manifest):
    """Validate production metadata before extraction or project writes."""
    if (manifest['schema_version'] != 2 or 'model_build' in manifest
            or any(role['kind'] != 'reports' for role in manifest['artifacts'])):
        raise ValueError('Invalid production package')
    targets = {}
    for item in manifest['files']:
        path = safe_path(item['path'])
        if 'delta' in item and not member_delta.production_eligible(item['path']):
            raise ValueError('Unsupported production member delta')
        if (path.parts[0] != PAYLOAD or type(item.get('mtime_ns')) is not int
                or not 0 < item['mtime_ns'] < 2**63):
            raise ValueError('Invalid production file metadata')
        targets[item['path']] = relative_path(Path(*path.parts[1:]).as_posix())
    if len(set(targets.values())) != len(manifest['files']):
        raise ValueError('Duplicate production destination')
    return targets


def finished_report(path):
    """Excel and PDF writers may be visible to reconciliation before closing."""
    if path.suffix == '.xlsx':
        return zipfile.is_zipfile(path)
    if path.suffix == '.pdf':
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - 1024))
            return stream.read().rstrip().endswith(b'%%EOF')
    return True
