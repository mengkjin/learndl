"""Tests for reward evaluation and experiment bundle persistence."""
from __future__ import annotations

__all__ = [
    'RewardTest',
    'BundleTest',
]

import json
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.res.experimental.rl.bundle import analyze_bundle, create_bundle, send_bundle
from src.res.experimental.rl.data import make_synthetic_panel
from src.res.experimental.rl.env import EpisodeRange, PortfolioEnv, zero_action
from src.res.experimental.rl.experiment import run_experiment
from src.res.experimental.rl.portfolio import PortfolioConstraints
from src.res.experimental.rl.reward import RewardConfig, RewardContext, RewardEvaluator


class RewardTest(unittest.TestCase):
    def _context(self) -> RewardContext:
        return RewardContext(
            decision_date=20250101,
            return_end_date=20250102,
            observation={"account": np.array([1.0, 0.0], dtype=np.float32)},
            current_weights=np.array([0.4, 0.4]),
            target_weights=np.array([0.5, 0.5]),
            end_weights=np.array([0.6, 0.3]),
            end_cash=0.1,
            nav_multiplier=0.98,
            net_return=-0.02,
            turnover=0.5,
            fee_fraction=0.001,
            execution={"rejected_buys": 0},
        )

    def test_default_and_parameterized_reward_are_hand_checkable(self) -> None:
        context = self._context()
        legacy = RewardEvaluator(RewardConfig(), 100.0)(context)
        self.assertAlmostEqual(legacy.reward, 100 * np.log(0.98))
        configured = RewardEvaluator(
            RewardConfig(turnover_penalty=0.01, downside_penalty=2.0, concentration_penalty=0.1), 100.0,
        )(context)
        expected = 100 * (np.log(0.98) - 0.01 * 0.5 - 2.0 * 0.02**2 - 0.1 * (0.6**2 + 0.3**2))
        self.assertAlmostEqual(configured.reward, expected)
        self.assertAlmostEqual(configured.reward, sum(configured.components.values()))

    def test_environment_records_reward_components_without_double_charging_fee(self) -> None:
        panel = make_synthetic_panel(20, 12, 3, seed=4)
        env = PortfolioEnv(
            panel, EpisodeRange(0, 10), PortfolioConstraints(6, 3, 0.4, fee_rate=0.001),
            reward_config=RewardConfig(turnover_penalty=0.01),
        )
        env.reset(seed=1)
        _, reward, _, _, info = env.step(zero_action(env.action_space, np.float32))
        expected = 100 * (np.log(info["period_return"] + 1.0) - 0.01 * info["turnover"])
        self.assertAlmostEqual(reward, expected)
        self.assertIn("reward_component/log_growth", info)
        self.assertIn("reward_component/turnover_penalty", info)
        self.assertGreaterEqual(info["fee_estimate"], 0.0)

    def test_saved_reward_entrypoint_keeps_the_original_config(self) -> None:
        legacy = 'src.res.rl_experimental.reward:example_drawdown_aware_reward'
        current = 'src.res.experimental.rl.reward:example_drawdown_aware_reward'
        old = RewardEvaluator(RewardConfig(custom_function=legacy), 10.)
        new = RewardEvaluator(RewardConfig(custom_function=current), 10.)
        self.assertEqual(old(self._context()), new(self._context()))
        self.assertEqual(old.metadata['config']['custom_function'], legacy)
        self.assertEqual(old.metadata['source_sha256'], new.metadata['source_sha256'])
        self.assertEqual(RewardEvaluator(None, 1.).entrypoint, 'src.res.experimental.rl.reward:builtin_reward')

    def test_custom_reward_metadata_and_nonfinite_result(self) -> None:
        config = RewardConfig(
            custom_function="src.res.experimental.rl.reward:example_drawdown_aware_reward",
            custom_params={"downside_penalty": 3.0, "turnover_penalty": 0.002},
        )
        evaluator = RewardEvaluator(config, 10.0)
        result = evaluator(self._context())
        self.assertTrue(np.isfinite(result.reward))
        self.assertEqual(evaluator.metadata["entrypoint"], config.custom_function)
        self.assertIsNotNone(evaluator.metadata["source_sha256"])


class BundleTest(unittest.TestCase):
    def _run(self, root: Path) -> Path:
        run = root / "run-1"
        run.mkdir()
        (run / "status.json").write_text(json.dumps({"status": "success"}), encoding="utf-8")
        (run / "metrics.json").write_text("{}", encoding="utf-8")
        (run / "report.html").write_text("<h1>ok</h1>", encoding="utf-8")
        (run / "best_model.zip").write_bytes(b"model" * 80)
        (run / "panel.npz").write_bytes(b"must not ship")
        return run

    def test_split_verify_extract_and_exclude_panel(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = create_bundle(self._run(root), root / "bundles", max_part_bytes=120)
            definition = json.loads(metadata.read_text())
            self.assertGreater(len(definition["parts"]), 1)
            self.assertEqual(definition["parts"][0]["name"], "run-1.zip.001")
            sizes = [part["size"] for part in definition["parts"]]
            self.assertLessEqual(max(sizes), 120)
            self.assertLessEqual(max(sizes)-min(sizes), 1)
            extracted = analyze_bundle(metadata.parent / definition["parts"][0]["name"], root / "received")
            self.assertTrue((extracted / "report.html").is_file())
            self.assertFalse((extracted / "panel.npz").exists())
            self.assertTrue((extracted / "local_analysis.json").is_file())

    @unittest.skipUnless(shutil.which('7zz') or shutil.which('7z'), 'requires 7-Zip')
    def test_numeric_zip_volumes_extract_without_project_tools(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = self._run(root)
            metadata = create_bundle(run, root / 'bundles', max_part_bytes=120)
            definition = json.loads(metadata.read_text())
            first = metadata.parent / definition['parts'][0]['name']
            executable = shutil.which('7zz') or shutil.which('7z')
            if executable is None:
                raise AssertionError('7-Zip missing')
            subprocess.run([executable, 'x', str(first), f'-o{root}/unpacked'], check=True, capture_output=True)
            for name in ('report.html', 'best_model.zip', 'status.json'):
                self.assertEqual((root/'unpacked'/name).read_bytes(), (run/name).read_bytes())

    def test_legacy_part_names_still_verify_and_extract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = create_bundle(self._run(root), root / 'bundles', max_part_bytes=120)
            definition = json.loads(metadata.read_text())
            for part in definition['parts']:
                old_name = part['name'].replace('.zip.', '.zip.part')
                (metadata.parent/part['name']).rename(metadata.parent/old_name)
                part['name'] = old_name
            metadata.write_text(json.dumps(definition))
            extracted = analyze_bundle(metadata.parent/definition['parts'][0]['name'], root/'received')
            self.assertEqual((extracted/'report.html').read_text(), '<h1>ok</h1>')
            bodies = []
            send_bundle(metadata, transport=lambda title, body, recipient, files: bodies.append(body) or True)
            self.assertEqual(bodies[0],
                             'Run: run-1\nAttachment: run-1.zip.part001\n'
                             'Keep the .parts.json file beside all parts, then run analyze-bundle locally.')

    def test_corrupt_part_and_unsafe_archive_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = create_bundle(self._run(root), root / "bundles", max_part_bytes=10_000)
            definition = json.loads(metadata.read_text())
            part = metadata.parent / definition["parts"][0]["name"]
            part.write_bytes(part.read_bytes() + b"corrupt")
            with self.assertRaisesRegex(ValueError, "size/hash"):
                analyze_bundle(metadata, root / "received")

            unsafe = root / "unsafe.zip"
            with zipfile.ZipFile(unsafe, "w") as archive:
                archive.writestr("../escape", "bad")
            import hashlib

            unsafe_meta = root / "unsafe.parts.json"
            unsafe_meta.write_text(json.dumps({
                "run_id": "unsafe", "archive_name": "unsafe.zip",
                "archive_sha256": hashlib.sha256(unsafe.read_bytes()).hexdigest(),
                "parts": [{"name": "unsafe.zip", "size": unsafe.stat().st_size,
                           "sha256": hashlib.sha256(unsafe.read_bytes()).hexdigest()}],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsafe bundle member"):
                analyze_bundle(unsafe_meta, root / "unsafe-output")

    def test_delivery_retries_only_failed_parts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = create_bundle(self._run(root), root / "bundles", max_part_bytes=120)
            calls: list[str] = []

            def first(_title, _body, _recipient, attachments):
                calls.append(attachments[0].name)
                return len(calls) != 1

            state = send_bundle(metadata, "user@example.com", transport=first)
            failed = [name for name, item in state["parts"].items() if not item["sent"]]
            self.assertEqual(len(failed), 1)
            retried: list[str] = []

            def second(_title, _body, _recipient, attachments):
                retried.append(attachments[0].name)
                return True

            final = send_bundle(metadata, "user@example.com", only_failed=True, transport=second)
            self.assertEqual(retried, failed)
            self.assertTrue(all(item["sent"] for item in final["parts"].values()))

    def test_failed_experiment_still_produces_diagnostic_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            config.write_text(json.dumps({
                "alpha": "pred@missing", "start": 20250102, "end": 20250228,
                "snapshot_dir": str(root / "snapshot"), "output_root": str(root / "output"),
                "training": {"device": "cpu"},
            }), encoding="utf-8")
            ready = []
            with patch(
                "src.res.experimental.rl.experiment._snapshot", side_effect=FileNotFoundError("missing alpha"),
            ), self.assertRaisesRegex(RuntimeError, "diagnostic bundle"):
                run_experiment(config, no_email=True, bundle_ready=ready.append)
            metadata = next((root / "output/bundles").glob("*.parts.json"))
            self.assertEqual(ready, [metadata.resolve()])
            definition = json.loads(metadata.read_text())
            part = metadata.parent / definition["parts"][0]["name"]
            with zipfile.ZipFile(part) as archive:
                status = json.loads(archive.read("status.json"))
                self.assertEqual(status["status"], "failed")
                self.assertIn("failure_report.html", archive.namelist())


if __name__ == "__main__":
    unittest.main()
