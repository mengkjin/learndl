"""Read indexed model builds and prepare comparable performance and training summaries."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from threading import Lock
from uuid import uuid4

__all__ = ['ComparisonShelf', 'training_summary']

from src.shared.model_report import DETAIL_REPORT, resolve_report

_REPORT = f'results/{DETAIL_REPORT}'
_LEGACY_REPORT = 'results/detailed_alpha_data.xlsx'
_SUMMARY = re.compile(
    r'#(?P<replica>\d+)\s*@(?P<date>\d{8})\s*\|Trial\d+-\d+\s+ModelEpoch#(?P<epochs>\d+)'
    r'[^|\n]*\|BestAttempt\s+Trial\d+-\d+[^\n]*'
)
_BEST = re.compile(r'\|best Trial\d+-\d+ \[Ph\d+ Ep(\d+)\]')
_COST = re.compile(r'\|Cost\s*(\d+(?:\.\d+)?)Min')


@dataclass(frozen=True)
class Source:
    name: str
    report: Path
    markdown: Path | None = None
    html: tuple[Path, ...] = ()


def training_summary(markdown, html):
    """Use the latest completed summary per training date and replica."""
    from src.res.model.analytic.original_comparison import LogText

    rows = {}
    for path in [*html, *([markdown] if markdown else [])]:
        content = path.read_text(encoding='utf-8', errors='replace')
        if path.suffix.lower() == '.html':
            parser = LogText()
            parser.feed(content)
            content = '\n'.join(parser.parts)
        for match in _SUMMARY.finditer(content):
            line = match[0]
            best, cost = _BEST.search(line), _COST.search(line)
            rows[match['date'], match['replica']] = {
                # FittingEpochs.model_epoch already excludes its initial sentinel.
                'epochs': int(match['epochs']),
                'best_epoch': int(best[1]) + 1 if best else None,
                'minutes': float(cost[1]) if cost else None,
            }
    summary = {}
    for key in ('epochs', 'best_epoch', 'minutes'):
        values = [row[key] for row in rows.values() if row[key] is not None]
        if values:
            summary[key] = {'mean': sum(values) / len(values), 'n': len(values)}
    return summary


def _revision(path):
    try:
        info = path.stat()
        return info.st_ino, info.st_mtime_ns, info.st_size
    except FileNotFoundError:
        return None


@lru_cache(maxsize=6)
def _calculate(sources, parameters, revisions):
    from src.res.model.analytic.compare import CompareConfig, CompareModelSpec, compare_models

    result = compare_models([CompareModelSpec(source.report, name=source.name) for source in sources],
                            config=CompareConfig(**json.loads(parameters)), display=False,
                            generate_figures=False, export=False, allow_partial=True)
    training = []
    for source in sources:
        try:
            metrics = training_summary(source.markdown, source.html)
        except OSError:
            metrics = {}
        if metrics:
            training.append({'model': source.name, **metrics})
    if training:
        import pandas as pd

        result.tables['training_summary'] = pd.DataFrame([
            {'model': row['model'], **{f'{metric}_{field}': value
                                    for metric, stats in row.items() if metric != 'model'
                                    for field, value in stats.items()}}
            for row in training
        ])
    return result, training


def _records(frame):
    return json.loads(frame.to_json(orient='records'))


class ComparisonShelf:
    """Resolve indexed sources and retain recent comparison results for export."""

    def __init__(self, catalog):
        self.catalog = catalog
        self.results = OrderedDict()
        self.export_lock = Lock()

    def sources(self, data, guest):
        selected, extra = data.get('models', []), data.get('extra', [])
        if not isinstance(selected, list) or not isinstance(extra, list):
            raise ValueError('Invalid source selection')
        if extra and guest:
            raise PermissionError
        from .artifact_library import real_tree
        from src.res.model.workflow.model_management import inventory

        records = inventory(self.catalog.management_context()) if selected else {}
        inventory_rows = {(row['model_id'], row['build']): row for row in records.values()}
        views = self.catalog._model_views() if selected else {}
        indexed = defaultdict(list)
        for row in sorted(self.catalog.rows().values(), key=lambda row: row.get('stamp', '') or '') if selected else ():
            if row.get('model') and not row.get('trashed'):
                indexed[self.catalog.model_id(row), row.get('build', '')].append(row)
        found = []
        for selection in selected:
            if not isinstance(selection, dict) or not all(isinstance(selection.get(key), str) for key in ('id', 'build')):
                raise ValueError('Invalid model version')
            identity = selection['id'], selection['build']
            entry = inventory_rows.get(identity)
            if not entry or views.get(identity[0], {}).get(identity[1], 'active') != 'active':
                raise ValueError('Model version is unavailable or hidden')
            rows = indexed[identity]
            files = {row.get('relative'): row['path'] for row in rows}
            # A missing workbook still permits training comparisons. Only use indexed reports.
            report = files.get(_REPORT) or files.get(_LEGACY_REPORT) or resolve_report(real_tree(entry['path']) / 'results')
            if _REPORT not in files and _LEGACY_REPORT not in files and report.exists():
                raise ValueError(f"Report is not indexed for {entry['name']}")
            logs = tuple(sorted((real_tree(path) for relative, path in files.items()
                                if relative and relative.startswith(('logs/html/', 'run_logs/html/')) and path.suffix.lower() == '.html'),
                                key=lambda path: path.stat().st_mtime_ns))
            found.append(dict(name=entry['name'], host=entry['host'], build=identity[1],
                              report=real_tree(report), markdown=files.get('logs/train.md'), html=logs))
        for file in extra:
            if not isinstance(file, str):
                raise ValueError('Enter one report path per line')
            path = Path(file).expanduser().resolve()
            report = resolve_report(path / 'results') if path.is_dir() else path
            if report.suffix.lower() not in ('.tar', '.xlsx') or not report.is_file():
                raise ValueError('Select an existing Feather report, XLSX report or model directory')
            found.append(dict(name=path.name if path.is_dir() else path.stem, host='', build='',
                              report=report, markdown=None, html=()))
        if len(found) < 2 or len({item['report'] for item in found}) != len(found):
            raise ValueError('Select at least two distinct model versions')
        counts = defaultdict(int)
        for item in found:
            counts[item['name']] += 1
        return tuple(Source(
            item['name'] if counts[item['name']] == 1 else
            ' · '.join(filter(None, (item['name'], item['host'], item['build']))) + f' ({index + 1})',
            item['report'], real_tree(item['markdown']) if item['markdown'] else None, item['html']
        ) for index, item in enumerate(found))

    def calculate(self, data, guest):
        from src.res.model.analytic.compare import CompareConfig

        sources = self.sources(data, guest)
        parameters = data.get('parameters', {})
        allowed = {'start', 'end', 'periods', 'custom_periods', 'submodel', 'ic_benchmark', 'top_sheet',
                   'top_strategy', 'top_benchmark', 'top_suffix', 'top_n', 'rolling_window', 'corr_method'}
        if not isinstance(parameters, dict) or set(parameters) - allowed:
            raise ValueError('Invalid comparison settings')
        CompareConfig(**parameters).validate()
        revisions = tuple(_revision(path) for source in sources
                          for path in (source.report, *([source.markdown] if source.markdown else []), *source.html))
        result, training = _calculate(sources, json.dumps(parameters, sort_keys=True), revisions)
        with self.export_lock:
            key = uuid4().hex
            self.results[key] = (result, bool(data.get('extra')))
            if len(self.results) > 8:
                self.results.popitem(last=False)
        return {
            'id': key, 'top_n': parameters.get('top_n', 50), 'summary': _records(result.summary), 'training': training,
            'curves': {kind: _records(result.tables[kind + '_series'][columns])
                       for kind, columns in [('ic', ['date', 'model', 'ic', 'cum_ic']),
                                             ('top', ['date', 'model', 'cum_pf', 'cum_excess', 'path_gap'])]
                       if kind + '_series' in result.tables},
            'windows': {kind: result.metadata.get(kind + '_window') for kind in ('ic', 'top')},
            'periods': {key: _records(frame) for key, frame in result.tables.items() if key.endswith('_periods')},
            'correlations': {key: _records(frame.rename_axis('model').reset_index())
                             for key, frame in result.correlations.items()},
            'diagnostics': _records(result.diagnostics) if not guest else [
                {**row, 'reason': 'Report could not be read'} if row['template'] == 'report' and row.get('model')
                else row for row in _records(result.diagnostics)
            ],
            'methodology': result.metadata['methodology'],
        }

    def export(self, key, format_, guest):
        from src.res.model.analytic.compare.report import build_figures

        if format_ not in ('xlsx', 'pdf'):
            raise ValueError('Select Excel or PDF')
        with self.export_lock:
            if not isinstance(key, str) or key not in self.results:
                raise ValueError('Comparison expired. Run the comparison again.')
            result, admin_only = self.results[key]
            if guest and admin_only:
                raise PermissionError
            if not result.output_paths:
                build_figures(result)
                try:
                    result.export()
                finally:
                    result.figures.clear()
            return result.output_paths[format_]
