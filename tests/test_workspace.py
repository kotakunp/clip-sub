import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from webapp import server
from webapp.workspace import workspace


class Workspaces(unittest.TestCase):
    def test_live_servers_and_abandoned_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / ("run-" + "d" * 32)
            old.mkdir()
            (old / ".owner").write_bytes(old.name.encode())
            unrelated = root / "clip.mp4"
            unrelated.write_bytes(b"keep")
            with workspace(root) as first:
                self.assertFalse(old.exists())
                data = first / "input"
                data.write_bytes(b"demo")
                with workspace(root) as second:
                    self.assertNotEqual(first, second)
                    self.assertEqual(data.read_bytes(), b"demo")
                self.assertFalse(second.exists())
                self.assertTrue(data.exists())
            self.assertFalse(first.exists())
            self.assertTrue(unrelated.exists())

    def test_failed_bind_never_touches_work_root(self):
        with patch.object(server, "ThreadingHTTPServer", side_effect=OSError("busy")), \
                patch.object(server, "workspace") as scratch, patch("sys.argv", ["server", "--no-browser"]):
            self.assertEqual(server.main(), 1)
            scratch.assert_not_called()
