"""Offline boundary tests. Neither install services nor contact the real cloud."""

from __future__ import annotations
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from src.automation.scheduling import autofix_store, backup_service, rollback_control
from src.automation.baidu_backup import cli
from src.automation.baidu_backup.state_bundle import BasePoint, capture_state, read_state
from src.automation.backup_state_export import ledger_sources
from tests.automation import test_remote_operations as remote


class Operations(unittest.TestCase):
    def test_rollback_holds_backup(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            state = base / "backup"
            state.mkdir()
            (state / "enabled").touch()
            (state / "target").write_text("/backup")
            pauses = base / "autofix"
            autofix_store.initialize(pauses, base / "checkout")
            (pauses / "data-rollback.json").write_text("{}")
            self.assertTrue(rollback_control.active(pauses))
            with (
                patch.object(backup_service, "state_dir", return_value=state),
                patch.object(autofix_store, "state_dir", return_value=pauses),
            ):
                for path, content in backup_service.backup_targets().items():
                    path.write_bytes(bytes.fromhex(content))
            old = os.umask(0o077)
            self.addCleanup(os.umask, old)
            with (
                patch.object(cli, "Baidu"),
                patch.object(cli, "_run", return_value=0) as run,
            ):
                self.assertEqual(
                    cli.main(["--config", str(state / "worker.json"), "tick"]), 0
                )
            self.assertEqual(run.call_count, 0)

    def test_output_inventory(self):
        t = remote.RemoteOperationsTest()
        self.addCleanup(t.doCleanups)
        t.setUp()
        root = t.share.parent / "runtime"
        folder = root / "task_journal" / "outputs"
        folder.mkdir(parents=True)
        for i in range(777):
            (folder / f"{i:064x}.json").write_text(str(i))
        sources = ledger_sources(root, t.linux)
        payload = capture_state(
            sources,
            host="linux",
            git_revision="a" * 40,
            base=BasePoint(1, "a" * 32, "b" * 64),
            staging=root,
        )


        manifest, contents = read_state(payload)
        self.assertEqual(manifest['format'], 2)
        for i in range(777):
            self.assertEqual(contents[f'tasks/outputs/{i:064x}.json'], str(i).encode())
