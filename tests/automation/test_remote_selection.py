"""Exercise remote training with synthetic schedules, temporary builds and a fake local registry."""

from __future__ import annotations
from unittest.mock import patch
import unittest
from tests.models import test_schedule_resume as resume
from tests.automation import test_remote_training as remote
from src.res.model.runtime.lifecycle import ModelLifecycle
from src.automation.remote_operations.training import _plan, validate_marker
from src.automation.remote_operations.protocol import new_request
from src.automation.remote_operations.service import accept


class Boundary(unittest.TestCase):
    def fixture(self, cls):
        obj = cls()
        self.addCleanup(obj.doCleanups)
        obj.setUp()
        return obj

    def test_signed_test_only_request_excludes_registered_build(self):
        source = self.fixture(resume.LegacyScheduleTest)
        peer = self.fixture(remote.RemoteTrainingTest)
        name = "gru_day_new_rtn"
        plan = "current/" + name
        registered = source.copy_run(2)
        self.enterContext(
            patch.object(
                ModelLifecycle,
                "registrations",
                return_value=[
                    {
                        "base": str(registered),
                        "name": registered.name,
                        "stage": "production",
                    }
                ],
            )
        )
        self.assertTrue(ModelLifecycle(registered).is_registered())
        peer.plans[plan] = {
            "roles": ["codex"],
            "data_revision": "test-1",
            "worklist": True,
        }
        opts = {"resume": True, "stage": 2, "short_test": False}
        peer.worklist["_sources"][name] = {
            "reference": name,
            "revision": {"git_commit": "fixture"},
            "options": opts,
        }
        peer.worklist["fit"] = [dict(name=name, **opts)]
        _, fp, options, _ = _plan(plan, "codex", peer.worklist, peer.plans)
        request = new_request(
            peer.peer, "training.submit", parameters={"plan": plan, "fingerprint": fp}
        )
        response = accept(peer.config, peer.peer.sign("request", request))
        payload = remote._payload(response)
        self.assertEqual(payload["state"], "succeeded", payload["result"])
        state = remote.WorklistState(name)
        marker = state.pending_remote_request()
        self.assertIsNotNone(marker)
        validate_marker(marker, peer.worklist)
        args = remote.WorklistState.options(peer.worklist, name)
        self.assertEqual(options, args)
        trainer = resume.LegacyTrainer(short_test=args["short_test"])
        trainer._kwargs.update(
            stage=args["stage"], resume=int(args["resume"]), resume_selection="latest"
        )
        cfg = trainer.execute()
        self.assertNotIn("fit", cfg.queue_of_stages)
        self.assertNotEqual(cfg.base_path.base, registered)
