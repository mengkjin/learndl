"""Keep physical business-table serialization behind validated storage routes."""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
import unittest


_WRITES = frozenset({
    'to_feather', 'to_parquet', 'write_ipc', 'write_ipc_stream', 'write_parquet',
    'write_feather', 'write_table', 'write_dataset', 'ParquetWriter', 'new_file', 'new_stream',
    'sink_ipc', 'sink_parquet',
})
_REVIEWED = {
    ('src/proj/db/io/dataframe.py', 'write', 'write_table'),
    ('src/proj/db/io/dataframe.py', 'write', 'write_feather'),
    ('src/data/download/other_source/rcquant/storage.py', 'atomic_frame', 'write_feather'),
    ('src/data/download/other_source/rcquant/storage.py', 'atomic_frame', 'write_ipc'),
    ('src/data/download/other_source/rcquant/sec_storage_recovery.py', '_transcode_period', 'write_feather'),
    ('src/data/download/tushare/basic/financial_history.py', 'stage', 'write_feather'),
    ('src/data/update/hfm/updater.py', '_transfer_table', 'write_feather'),
    ('src/shared/model_report.py', '_encode', 'write_feather'),
    ('src/shared/model_report.py', 'write_report_snapshot', 'to_feather'),
}


class _WriterCalls(ast.NodeVisitor):
    def __init__(self, path: str):
        self.path = path
        self.scope = '<module>'
        self.calls: Counter[tuple[str, str, str]] = Counter()

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef):
        parent = self.scope
        self.scope = node.name
        self.generic_visit(node)
        self.scope = parent

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ''
        if name in _WRITES:
            self.calls[self.path, self.scope, name] += 1
        self.generic_visit(node)


class StorageWriterRoutesTest(unittest.TestCase):
    def test_all_direct_serializers_have_an_explicit_storage_route(self):
        root = Path(__file__).resolve().parents[2]
        version_patches = root / 'scripts' / '.version_patch'
        calls: Counter[tuple[str, str, str]] = Counter()
        for folder in (root / 'src', root / 'scripts'):
            for path in folder.rglob('*.py'):
                if path.is_relative_to(version_patches):
                    continue
                finder = _WriterCalls(path.relative_to(root).as_posix())
                finder.visit(ast.parse(path.read_text(encoding='utf-8')))
                calls.update(finder.calls)
        self.assertEqual(calls, Counter(_REVIEWED))
