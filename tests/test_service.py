import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from service import app as api


class ServiceTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(api, root=root, exe=Path(sys.executable),
                                         output=root / "out", task=None, job={"status": "idle"}))
        (root / "data/raw/tmtv/test/example/images").mkdir(parents=True)
        self.engine = root / "models/tensorrt/yolo11n_tmtv_extra_fp16.engine"
        self.engine.parent.mkdir(parents=True)
        self.client = self.enterContext(TestClient(api.app, base_url="http://localhost"))

    def wait_for(self, status):
        for _ in range(200):
            state = self.client.get("/tracking/status").json()
            if state["status"] == status:
                return state
            time.sleep(.02)
        self.fail(state)

    def start(self):
        return self.client.post("/tracking/start", json={"source": "example"})

    def test_known_inputs_only(self):
        self.assertFalse(self.client.get("/health").json()["ready"])
        self.assertEqual(self.start().status_code, 503)
        self.assertEqual(self.client.post("/tracking/start", json={"source": "../file"}).status_code, 404)
        self.assertEqual(self.client.post("/tracking/start", json={"source": "example", "model": "x"}).status_code, 422)

    def test_telemetry(self):
        # Use Python as a small process emitting the native worker's stdout protocol.
        self.engine.write_text("for i in range(1, 13): print(i, 100 if i <= 10 else 20, 4, 2)")
        self.assertEqual(self.start().status_code, 202)
        state = self.wait_for("completed")
        self.assertEqual((state["frames"], state["fps"], state["p95_ms"]), (12, 50, 20))
        self.assertIn("eoir_fps 50.0", self.client.get("/metrics").text)

    def test_stop_and_conflict(self):
        self.engine.write_text(
            "import sys,time,pathlib\n"
            "while not (pathlib.Path(sys.argv[2]) / '.stop').exists(): time.sleep(.01)\n"
            "sys.exit(3)"
        )
        job = self.start().json()
        self.assertEqual(self.start().status_code, 409)
        self.assertEqual(self.client.post("/tracking/stop?job_id=stale").status_code, 409)
        self.assertEqual(self.client.post("/tracking/stop", params={"job_id": job["id"]}).status_code, 202)
        self.assertEqual(self.wait_for("stopped")["exit_code"], 3)

    def test_worker_error_releases_slot(self):
        self.engine.write_text("raise SystemExit(1)")
        self.start()
        self.wait_for("failed")
        self.assertFalse(self.client.get("/health").json()["busy"])
