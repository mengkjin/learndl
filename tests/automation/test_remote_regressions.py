"""Cross-process remote operations, queue fairness and durable request history."""

from __future__ import annotations

import unittest
from unittest.mock import patch
from tests.automation import test_remote_training as tt, test_remote_operations as ot
from src.automation.remote_operations.service import (
    OperationsClient,
    mailbox_tick,
    accept,
)
from src.automation.remote_operations.protocol import new_request
from src.automation.remote_operations import reports
from src.shared.file_ops import atomic_json


class RemoteRegressionTest(unittest.TestCase):
    def fixture(self, cls):
        case = cls()
        self.addCleanup(case.doCleanups)
        case.setUp()
        return case

    def test_outcome_keeps_original_success(self):
        t = self.fixture(tt.RemoteTrainingTest)
        ref = tt._REFERENCE
        name = ref.split("/")[-1]
        t.worklist["_sources"][name] = {
            "reference": ref,
            "revision": {"git_commit": "old"},
            "options": {},
        }
        t.worklist["fit"] = [name]
        entry = t.plans[tt._PLAN]
        entry.pop("prerequisites")
        entry["worklist"] = True
        request, _, response = t.submit()
        self.assertEqual(tt._payload(response)["state"], "succeeded")
        state = tt.WorklistState(ref)
        rev = state.revisions(ref, worklist=t.worklist)
        state.save(status="success", revisions=rev, training_run_ids=["A"])
        self.assertFalse(state.pending_remote_request())
        self.assertEqual(state.revisions(ref, worklist=t.worklist), rev)
        t.worklist["_sources"][name]["revision"] = {"git_commit": "new"}
        changed = state.revisions(ref, worklist=t.worklist)
        self.assertNotEqual(changed, rev)
        self.assertNotEqual(
            state.decision(state.read(), changed, force=False, resume=False)[0],
            "completed",
        )
        state.save(status="running", revisions=changed, training_run_ids=["B"])
        self.assertNotIn("training_request", changed)
        self.assertFalse(state.pending_remote_request())
        self.assertNotIn(name, state.requested_schedules())
        query = new_request(
            t.peer, "training.status", parameters={"request_id": request["id"]}
        )
        status = tt._payload(accept(t.config, t.peer.sign("request", query)))["result"]
        self.assertEqual((status["phase"], status["training_runs"]), ("success", ["A"]))

    def test_mailbox_progress(self):
        t = self.fixture(ot.RemoteOperationsTest)
        client = OperationsClient(t.mac)
        sent = client.submit("host.inspect", prefer_ssh=False)
        directory = next(t.share.glob("remote_operations/*/requests"))
        for i in range(16):
            atomic_json(directory / f"{i:032x}.json", {})
        with patch("src.automation.remote_operations.service.logger"):
            for _ in range(3):
                mailbox_tick(t.linux)
        self.assertIsNotNone(client.status(sent["request_id"]))

    def test_report_queue_progress(self):
        t = self.fixture(ot.RemoteOperationsTest)
        client = OperationsClient(t.mac)
        with patch.object(reports, "_enabled", return_value=True):
            ids = []
            for n in [1, 2]:
                msg = new_request(
                    client.peer,
                    "diagnostic.collect",
                    parameters={"run_id": f"{n:032x}"},
                )
                ids.append(msg["id"])
                self.assertEqual(
                    tt._payload(accept(t.linux, client.peer.sign("request", msg)))[
                        "state"
                    ],
                    "succeeded",
                )
            root = t.share.parent / "reports"
            root.mkdir()
            (root / ids[0]).write_text("{")
            with (
                patch.object(reports, "_file", side_effect=lambda i: root / i),
                patch.object(reports, "logger"),
                patch.object(reports.subprocess, "run") as run,
            ):
                for _ in range(3):
                    reports.worker(t.linux)
                self.assertGreater(run.call_count, 0)

    def test_starting_research_yields_at_first_checkpoint(self):
        from tests.automation import test_research_pause as rp

        t = self.fixture(rp.ResearchPauseTest)
        run = {"id": "a" * 32, "owner": "idle_worklist", "phase": "starting"}
        t.store.put(run)
        pause = t._pause(mode="yield")
        self.assertTrue(pause["active"])
        running = dict(
            run,
            phase="running",
            pid=rp.os.getpid(),
            process_created=rp.psutil.Process().create_time(),
            boot_id="boot",
            research_pause_contract=1,
        )
        t.store.put(running)
        with patch.dict(rp.os.environ, {"LEARNDL_MANAGED_RUN": run["id"]}):
            request = rp.research_pause.checkpoint_request()
            assert request is not None
            self.assertTrue(rp.research_pause.mark_saving(request))
            with patch.object(rp.os, "getpid", return_value=rp.os.getpid() + 1):
                self.assertIsNone(rp.research_pause.checkpoint_request())

    def test_share_write_failure_preserves_private_gpu_observation(self):
        from tests.infra import test_host_status as hs
        from src.automation.artifact_exchange.share import ShareRoute

        t = self.fixture(ot.RemoteOperationsTest)
        root = t.share.parent
        sample = hs.ResourceSnapshot(
            100.2,
            (2000.0, 4000.0, 50.0),
            0.0,
            None,
            (hs.GPUUsage("0", "GPU", 0.0, 1000.0, 0.0),),
            (),
        )
        with (
            patch("psutil.boot_time", return_value=10),
            patch.object(hs.host_status.time, "time", return_value=100),
            patch.object(hs.host_status, "state_dir", return_value=root / "control"),
            patch.object(
                hs.host_status, "sample_resources", return_value=sample
            ) as sample_fn,
            patch.object(
                ShareRoute, "publish_json", side_effect=PermissionError
            ) as publish,
            patch(
                "src.automation.scheduling.gpu_accounting.collect_gpu_time"
            ) as record,
        ):
            hs.host_status.publish_host_status(
                t.linux, root, root / "runtime", root / "private", business={}
            )
            sample_fn.assert_called_once()
            publish.assert_called_once()
            record.assert_called_once()

    def test_console_resolves_endpoint_before_business_invocation(self):
        import subprocess, sys

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.shared.python_script",
                "scripts/.core/0.run_api_endpoint.py",
                "--qualname=src.api.pkgs.data.DataAPI.is_updated",
            ],
            text=True,
            capture_output=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])

    def test_stop_retry_stays_online(self):
        from src.api.pkgs.remote import RemoteAPI
        from subprocess import TimeoutExpired

        t = self.fixture(ot.RemoteOperationsTest)
        client = OperationsClient(t.mac)
        with (
            patch(
                "src.automation.remote_operations.service.run",
                side_effect=TimeoutExpired([], 1),
            ) as ssh,
            patch.object(ot.Config, "load", return_value=t.mac),
        ):
            result = client.submit("stop.preview", parameters={"run_id": "d" * 32})
            self.assertEqual(result["status"], "uncertain")
            RemoteAPI.resend(result["request_id"], expected_host="linux")
            self.assertEqual(ssh.call_count, 2)

    def test_publish_after_pause(self):
        import sqlite3
        from contextlib import closing
        from src.automation.remote_operations.service import receipt_database

        t = self.fixture(ot.RemoteOperationsTest)
        client = OperationsClient(t.mac)
        left = {
            "model": "a",
            "fingerprint": "1" * 32,
            "build": "build20261212.121212.1",
        }
        right = dict(left, model="b", fingerprint="2" * 32)
        with patch.object(reports, "_enabled", return_value=True):
            for operation, params in [
                ("diagnostic.collect", {"run_id": "a" * 32}),
                ("analysis.ic", {"left": left, "right": right}),
            ]:
                msg = new_request(client.peer, operation, parameters=params)
                self.assertEqual(
                    tt._payload(accept(t.linux, client.peer.sign("request", msg)))[
                        "state"
                    ],
                    "succeeded",
                )
            with closing(sqlite3.connect(receipt_database(t.linux))) as db, db:
                db.execute(
                    "UPDATE remote_report SET phase='prepared',updated=0 WHERE kind='diagnostic.collect'"
                )
            with (
                patch.object(reports, "_allowed_to_compute", return_value=False),
                patch.object(reports, "_file", return_value=t.share / "summary.json"),
                patch.object(
                    reports,
                    "_cached",
                    side_effect=lambda row, path: (
                        {"code": "ready"} if row["phase"] == "prepared" else None
                    ),
                ),
                patch.object(reports, "publish_safe", return_value=[]) as publish,
            ):
                for _ in range(2):
                    reports.worker(t.linux)
                self.assertGreater(publish.call_count, 0)
