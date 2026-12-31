import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from webapp import runtime, server


class Runtime(unittest.TestCase):
    def test_wrong_platform_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing"
            with patch.multiple(runtime, WINDOWS_X64=False, BUILT=path):
                self.assertEqual(runtime.engine(), path)
                self.assertFalse(runtime.engine_ready(path))
            path.write_bytes(b"wrong")
            self.assertFalse(runtime.verified(path, runtime.PREBUILT))
            self.assertTrue(runtime.verified(runtime.PREBUILT))

    def test_missing_probe_blocks_readiness(self):
        with patch.object(server, "FFPROBE", "/missing/not-a-program"):
            self.assertFalse(server.readiness()["ok"])
