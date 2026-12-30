"""Check legacy model captures and current build adoption."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.shared.artifact_config import Config
from src.shared.file_ops import file_sha256 as digest
from src.ops.artifact_exchange.model_builds import ALIAS, INDEX, adopt_history, apply_update
from src.ops.artifact_exchange.manifest import validate_model_members
from src.proj import PATH
from src.shared.file_ops import atomic_json


class ModelLayoutTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.models = self.root / 'models'
        self.config = Config(state=self.root / 'state', results=self.root / 'results', shared_root=self.root / 'share')
        self.enterContext(patch.object(Config, 'load', return_value=self.config))
        self.enterContext(patch.object(PATH, 'model', self.models))
        self.enterContext(patch.object(PATH, 'lc_machine', self.root / 'machine'))
        self.build = dict(name='build20261118.115135.0', fingerprint='a' * 32)

    def _deliver(self, base, sequence, contents, *, legacy=False):
        staging = self.root / 'incoming'
        files = []
        for name, value in contents.items():
            src = staging / name
            src.parent.mkdir(parents=True, exist_ok=True)
            src.write_text(value)
            files.append(dict(path=name, size=src.stat().st_size, sha256=digest(src)))
        packet = dict(id=str(sequence), run_id=str(sequence), host='host', task='model', files=files,
                      build_sequence=sequence, model_build=self.build)
        validate_model_members(packet)
        apply_update(base, staging, packet, {n: Path(n) for n in contents}, {}, legacy=legacy, normalize=True)
        return json.loads((base / INDEX).read_text())

    def test_conflicting_capture_paths_survive_order_retry_and_late_packets(self):
        old, new = 'html/capture.html', 'logs/html/capture.html'
        for order in ((old, new), (new, old)):
            with self.subTest(order=order):
                target = self.root / order[0].split('/')[0] / self.build['name']
                packet = {name: name for name in order}
                for sequence, contents in [(4, packet), (4, packet), (5, {old: 'updated'}), (3, {old: 'late'})]:
                    index = self._deliver(target, sequence, contents)
                    saved = index['layout_aliases'][old]
                    self.assertEqual((target / saved).read_text(), old if sequence == 4 else 'updated')
                    self.assertEqual((target / new).read_text(), new)
                    self.assertEqual(set(index['files']), {new, saved})

    def test_existing_direct_alias_survives_interrupted_canonical_update(self):
        base = self.root / self.build['name']
        old, new = 'html/session.html', 'logs/html/session.html'
        index = self._deliver(base, 1, {new: 'before'})
        atomic_json(base / INDEX, index | {'layout_aliases': {old: new}})
        from src.ops.artifact_exchange import model_builds
        replace_file = model_builds.replace_file

        def interrupt(source, destination):
            if destination == base / new:
                raise OSError('interrupted')
            replace_file(source, destination)

        packet = {old: 'revised historical', new: 'after'}
        with patch.object(model_builds, 'replace_file', side_effect=interrupt), self.assertRaises(OSError):
            self._deliver(base, 2, packet)
        retried = self._deliver(base, 2, packet)
        self.assertEqual((base / retried['layout_aliases'][old]).read_text(), 'revised historical')
        self.assertEqual((base / new).read_text(), 'after')

    def test_adoption_keeps_capture_aliases_and_rejects_conflicting_routes(self):
        root = self.config.results / 'external/models/host/model'
        history, target = root / 'build-legacy', root / self.build['name']
        old, new = 'html/session.html', 'logs/html/session.html'
        historical = self._deliver(history, 1, {old: 'old', new: 'current'}, legacy=True)
        saved = historical['layout_aliases'][old]
        formal = self._deliver(target, 2, {new: 'formal'})
        atomic_json(root / ALIAS, history.name)
        manifest = dict(model_build=self.build, adopt_legacy=True, host='host', task='model')
        atomic_json(target / INDEX, formal | {'layout_aliases': {old: new}})
        with self.assertRaisesRegex(ValueError, 'Conflicting model capture alias'):
            adopt_history(target, manifest, self.config, self.root / 'monitor')
        self.assertTrue((history / INDEX).exists())
        atomic_json(target / INDEX, formal)
        adopt_history(target, manifest, self.config, self.root / 'monitor')
        self.assertEqual(json.loads((target / INDEX).read_text())['layout_aliases'][old], saved)
        self._deliver(target, 3, {old: 'late delivery'})
        self.assertEqual((target / saved).read_text(), 'late delivery')
        self.assertEqual((target / new).read_text(), 'formal')
