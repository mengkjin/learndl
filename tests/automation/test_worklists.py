"""Worklist document ordering, operational independence and persisted identities."""
from __future__ import annotations

from hashlib import sha256
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.proj import PATH
from src.ops.scheduling.worklists import load, revision_for, version
from src.ops.scheduling.worklist_state import WorklistState

__all__ = ['WorklistsTest']


class WorklistsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.enterContext(patch.object(PATH, 'sched_worklists', self.root))
        self.enterContext(patch('src.res.model.lifecycle.training_history.git', return_value='commit'))
        self.times = {}
        self.enterContext(patch('src.ops.scheduling.worklists.git_time', side_effect=lambda p: self.times.get(p.name)))

    def write(self, name, body, timestamp):
        (self.root / name).write_text(body)
        self.times[name] = timestamp

    def test_order_is_git_time_and_name_not_main_or_mtime(self):
        self.write('main.yaml', 'fit: [main]\nshort_test: true\n', 2)
        self.write('z.yaml', 'fit: [z]\n', 1)
        self.write('a.yaml', 'fit: [a]\n', 1)
        worklist, _, errors = load(automatic=True)
        self.assertFalse(errors)
        self.assertEqual(list(WorklistState.entries(worklist)), ['a', 'z', 'main'])
        self.assertNotIn('short_test', WorklistState.options(worklist, 'a'))
        before = revision_for(worklist, 'a')
        self.write('main.yaml', 'fit: [changed]\n', 3)
        self.assertEqual(before, revision_for(load()[0], 'a'))

    def test_duplicates_bad_yaml_and_no_history_are_isolated(self):
        self.write('a.yaml', 'fit: [duplicate, valid]\n', 1)
        self.write('b.yaml', 'fit: [duplicate]\n', 2)
        self.write('bad.yaml', 'fit: [\n', 3)
        self.write('new.yaml', 'fit: [uncommitted]\n', None)
        worklist, _, errors = load(automatic=True)
        self.assertEqual(list(WorklistState.entries(worklist)), ['valid'])
        self.assertEqual(len(errors), 3)
        with self.assertRaises(ValueError):
            revision_for(worklist, 'duplicate')

    def test_deleted_file_disappears_and_standalone_defaults(self):
        self.write('main.yaml', 'fit: [main]\nresume: true\n', 1)
        self.assertTrue(WorklistState.options(load()[0], 'standalone')['resume'])
        (self.root / 'main.yaml').unlink()
        self.assertEqual(WorklistState.entries(load()[0]), {})
        self.assertFalse(WorklistState.options(load()[0], 'standalone')['resume'])

    def test_declarations_do_not_load_scheduler_or_trainer(self):
        subprocess.run([sys.executable, '-B', '-c', """
import sys
from src.res.model.workflow.worklist_spec import WorklistSpec

worklist = {'fit': ['first', {'name': 'second', 'after': 'first', 'mode': 'quick'}]}
options = WorklistSpec.declared_options(worklist, 'second')
assert options['after'] == 'first' and options['lifecycle']['mode'] == 'quick'
for name in ('src.ops', 'src.res.model.training', 'src.res.model.lifecycle', 'torch', 'pandas'):
    assert name not in sys.modules, name
from src.ops.scheduling.worklist_state import WorklistState
for name in ('src.ops.remote_operations.training', 'src.ops.scheduling.runtime', 'torch', 'pandas'):
    assert name not in sys.modules, name
"""], cwd=Path(__file__).resolve().parents[2], timeout=30, check=True)

    def test_prior_remote_completion_survives_missing_outcome_file(self):
        self.enterContext(patch.object(PATH, 'lc_machine', self.root))
        ledger = self.root / 'schedule_worklist'
        (ledger / 'requests').mkdir(parents=True)
        filename = sha256(b'one').hexdigest() + '.json'
        marker = {'id': 'a' * 32, 'schedule_name': 'family/one', 'remote': {'options': {'resume': False}}}
        revisions = {'schedule': {'path': 'one.yaml'}, 'training_request': marker, 'worklist': {'git_commit': 'old'}}
        prior = {'schema_version': 1, 'schedule_name': 'one', 'status': 'success', 'revisions': revisions}
        (ledger / filename).write_text(json.dumps(prior))
        (ledger / 'requests' / filename).write_text(json.dumps(marker))
        state = WorklistState('family/one')
        self.assertEqual(state.read(), prior)
        self.assertEqual(state.pending_remote_request(), {})
        self.assertEqual(state.requested_schedules(), [])
        self.assertEqual(state.decision(state.read(), revisions, force=False, resume=False), ('completed', False))
        self.assertEqual(version(revisions), sha256(json.dumps(revisions, sort_keys=True).encode()).hexdigest())
        self.assertFalse((ledger / 'remote_outcomes').exists())
