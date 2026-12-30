from pathlib import Path
import tempfile
import unittest

from src.ops.artifact_exchange.core import ArtifactSpec, publish_artifacts
from src.shared.artifact_config import Config
from src.ops.artifact_exchange.receiver import receive


class ArtifactUpgradeTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.shared = self.root / 'share'
        self.shared.mkdir()
        self.pub = Config(True, 'publisher', self.shared, self.root / 'pub', self.root / 'server')
        self.rec = Config(True, 'receiver', self.shared, self.root / 'rec', self.root / 'client')

    def test_tensorboard_discovery_reads_legacy_and_current_paths(self):
        from src.api.learndl_monitor.experiment_sources import synced_sources

        self.shared.joinpath('.stfolder').mkdir()
        events = self.root / 'events'
        events.mkdir()
        (events / 'events.tfevents.1').write_bytes(b'event')
        spec = ArtifactSpec(events, kind='tensorboard', category='model_training', experiment='nn@test',
                            destination='tensorboard')
        publish_artifacts('old', 'first', [spec], config=self.pub)
        target = Path(receive(self.rec)[0]['target'])
        canonical, = target.glob('results/tensorboard/*.zip')
        legacy = target / 'tensorboard' / canonical.name
        legacy.parent.mkdir()
        canonical.rename(legacy)
        before = (target / 'source.json').read_bytes()
        self.assertEqual(synced_sources(self.rec.results)['tensorboard'][0]['path'], str(legacy))
        canonical.parent.mkdir(parents=True, exist_ok=True)
        legacy.rename(canonical)
        self.assertEqual((target / 'source.json').read_bytes(), before)
        self.assertTrue(canonical.is_file())
        self.assertFalse(legacy.exists())
        self.assertEqual(synced_sources(self.rec.results)['tensorboard'][0]['path'], str(canonical))

    def test_results_workbook_preview_is_bounded_and_selects_sheet(self):
        from openpyxl import Workbook
        from src.api.learndl_monitor.artifact_library import Library

        book = Workbook()
        book.create_sheet('实验')
        sheet = book['实验']
        assert sheet is not None
        sheet['A1'] = '指标'
        sheet['B1'] = .25
        sheet['U1'] = 'outside visible columns'
        sheet['A41'] = 'outside visible rows'
        path = self.root / 'result.xlsx'
        book.save(path)
        catalog = Library('model_preview', self.rec, state=self.root / 'library')
        preview = catalog.spreadsheet({'type': 'file', 'path': path}, 0, '实验')
        self.assertEqual(preview, {'sheets': ['Sheet', '实验'], 'sheet': '实验', 'rows': [['指标', '0.25']]})
