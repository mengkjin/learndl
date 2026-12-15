"""Check compact model manifest storage and checksum validation."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.shared.model_manifest import ModelManifest


class ModelManifestTest(unittest.TestCase):
    def test_config_replacement_prunes_old_records_and_rejects_corruption(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / 'model_manifest.json'
        manifest = ModelManifest({})
        manifest.set_node('0:20260101:best', {'effective': {'scales': {2: 0.1, 10: 0.2}}})
        manifest.set_node('0:20260102:best', {'effective': {'training': 'old'}})
        manifest.write(path)
        manifest = ModelManifest.read(path)
        self.assertEqual(manifest.expanded_node('0:20260101:best')['effective'], {'scales': {'2': .1, '10': .2}})
        manifest.nodes.pop('0:20260102:best')
        manifest.write(path)
        document = json.loads(path.read_bytes())
        configs = document['_storage']['effective_configs']
        self.assertEqual(len(configs), 1)
        key = next(iter(configs))
        configs[key] = {'training': 'corrupt'}
        with self.assertRaisesRegex(ValueError, 'configuration failed its checksum'):
            ModelManifest(document)
        del configs[key]
        with self.assertRaisesRegex(ValueError, 'Invalid effective configuration reference'):
            ModelManifest(document)
