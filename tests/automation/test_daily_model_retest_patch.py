"""Verify resumable installation of historical model evaluation outputs."""
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from unittest import TestCase

from src.proj import PATH


class DailyModelRetestPatchTest(TestCase):
    def test_interrupted_install_keeps_old_outputs_and_training_artifacts(self):
        patch = run_path(str(PATH.main / 'scripts/.version_patch/0.7.28/002_retest_daily_models.py'))
        with TemporaryDirectory() as directory:
            base, work = Path(directory) / 'model', Path(directory) / 'work'
            for root, data in ((base, b'old'), (work / 'new', b'new')):
                (root / 'results').mkdir(parents=True)
                (root / 'results/basic_test.xlsx').write_bytes(data)
            (base / 'results/training.xlsx').write_bytes(b'training')
            (base / 'snapshot').mkdir()
            (base / 'snapshot/test_resume.json').write_text('{}')
            manifest = patch['_inventory'](work / 'new')
            backup = work / 'original/results/basic_test.xlsx'
            backup.parent.mkdir(parents=True)
            (base / 'results/basic_test.xlsx').rename(backup)
            for _ in range(2):
                patch['_install'](base, work, manifest)
            self.assertEqual((base / 'results/basic_test.xlsx').read_bytes(), b'new')
            self.assertEqual(backup.read_bytes(), b'old')
            self.assertEqual((base / 'results/training.xlsx').read_bytes(), b'training')
            self.assertFalse((base / 'snapshot/test_resume.json').exists())
