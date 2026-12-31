import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from webapp import server
from test_cli import DEMO, EXE, ffmpeg


@unittest.skipUnless(EXE.exists(), "release CLI required")
class Media(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(server.JOBS.clear)
        self.addCleanup(patch.stopall)
        patch.object(server, "QUEUE", server.queue.Queue()).start()

    def test_audio_only_track_selection(self):
        path = self.root / "tracks.mka"
        ffmpeg("-i", DEMO, "-f", "lavfi", "-i", "anullsrc=cl=stereo", "-map", "0:a", "-map", "1:a",
               "-ac:a:0", "1", "-c:a", "aac", "-t", "12", path)
        server.create_job("test", path.name, path.suffix, self.root, path, track=None)
        server.process_job("test")
        job = server.JOBS["test"]
        self.assertEqual(job["status"], "select")
        self.assertEqual(len(job["tracks"]), 2)
        job["track"] = 0
        with patch.object(server, "diarize", return_value=[(0.,12.,2)]) as diar:
            server.process_job("test")
            self.assertEqual(job["status"], "done", job["error"])
            self.assertGreater(abs(diar.call_args.args[0]).max(), .1)
        self.assertFalse(job["result"]["has_video"])
        self.assertTrue(job["result"]["words"])
        self.assertFalse(server.probe_media(job["playback"])["video"])
        preview = server.decode_audio(job["playback"], self.root / "preview.f32")
        self.assertGreater(abs(preview).max(), .1)

    def test_generated_preview_keeps_delay(self):
        path = self.root / "delayed.mkv"
        ffmpeg("-i", DEMO, "-itsoffset", "3", "-i", DEMO, "-map", "0:v", "-map", "1:a", "-c", "copy", path)
        probe = server.probe_media(path)
        out = self.root / "preview.mp4"
        server.make_preview(path, out, probe["video"], 0)
        import numpy as np

        def onset(samples):
            # Ignore low-level AAC padding/noise. Measure the first speech peak.
            return np.flatnonzero(np.abs(samples) > .1)[0] / 16000

        original = onset(server.decode_audio(DEMO, self.root / "original"))
        starts = []
        for i, source in enumerate([path, out]):
            samples = server.decode_audio(source, self.root / f"pcm{i}")
            starts.append(onset(samples))
            self.assertAlmostEqual(starts[-1] - original, 3., delta=.15)
        self.assertAlmostEqual(starts[0], starts[1], delta=.1)
