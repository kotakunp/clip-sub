import tempfile
import threading
import unittest
import sys
from pathlib import Path
from unittest.mock import patch
from webapp import server as s


class Jobs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(patch.stopall)
        self.root = Path(tmp.name)
        patch.multiple(s, WORK=self.root, RESERVED={}, JOBS={}, QUEUE=s.queue.Queue(),
                       SCRATCH=1, MAX_TOTAL=100, MAX_JOBS=1).start()

    def job(self):
        jid = s.reserve(4)
        root = self.root / jid
        root.mkdir()
        path = root / "input"
        path.write_bytes(b"data")
        s.create_job(jid, "demo", "", root, path)
        return jid, root

    def test_concurrent_reservations_and_disk_limits(self):
        self.assertIsNone(s.reserve(100))
        self.assertIsNotNone(s.reserve(99))
        self.assertIsNone(s.reserve(1))

    def test_ttl_and_reader_lease(self):
        jid, root = self.job()
        s.set_job(jid, status="done", touched=0)
        with s.media(jid) as path:
            s.expire()
            self.assertTrue(path.exists())
            self.assertTrue(s.discard(jid))
            self.assertTrue(path.exists())
        self.assertFalse(root.exists())
        jid, root = self.job()
        s.set_job(jid, status="select", touched=0)
        s.expire()
        self.assertFalse(root.exists())

    def test_queued_cancellation(self):
        jid, root = self.job()
        self.assertTrue(s.discard(jid))
        s.process_job(jid)
        self.assertFalse(root.exists())
        self.assertIsNone(s.snapshot_job(jid))

    def test_running_cancellation(self):
        jid, root = self.job()
        def cancel():
            s.discard(jid)
            self.assertTrue(root.exists())
            with self.assertRaises(s.PipelineError):
                s.run_cmd([sys.executable, "-c", "import time; time.sleep(10)"])
        with patch.object(s, "_process_job", side_effect=lambda _: cancel()):
            s.process_job(jid)
        self.assertFalse(root.exists())
