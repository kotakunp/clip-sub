import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "target/release" / ("tinyasr-mn.exe" if os.name == "nt" else "tinyasr-mn")
DEMO = ROOT / "demo/gaming-clip-demo.mp4"


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", *args], check=True, timeout=30)


def cli(path, *args, cwd=ROOT, check=True):
    return subprocess.run([EXE, path, "--model-dir", ROOT / "models", "-q", "-o", "-", "-f", "json", *args],
                          cwd=cwd, capture_output=True, timeout=30, check=check)


@unittest.skipUnless(EXE.exists(), "build the release CLI to run media integration tests")
class Decoder(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)

    @unittest.skipIf(os.name == "nt", "shell fixture")
    def test_noisy_failure_in_both_modes(self):
        stub = self.directory / "tools/ffmpeg/ffmpeg"
        stub.parent.mkdir(parents=True)
        stub.write_text("#!/bin/sh\ndd if=/dev/zero bs=1024 count=1024 >&2\necho END >&2\nexit 3\n")
        stub.chmod(0o755)
        for mode in ["auto", "en"]:
            proc = cli(DEMO, "--lang", mode, cwd=self.directory, check=False)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(b"END", proc.stderr)
            self.assertLess(len(proc.stderr), 9000)

    def test_demo_pcm_and_delayed_stream(self):
        raw = self.directory / "demo.f32"
        ffmpeg("-i", DEMO, "-ac", "1", "-af", "aresample=16000:async=1:first_pts=0", "-f", "f32le", raw)
        ref = json.loads(cli(DEMO, "--lang", "auto").stdout)
        self.assertEqual(ref["lang"], "en")
        self.assertEqual(ref["lines"], json.loads(cli(raw, "--lang", "auto", "--pcm-f32").stdout)["lines"])
        delayed = self.directory / "delayed.mp4"
        ffmpeg("-i", DEMO, "-itsoffset", "3", "-i", DEMO, "-map", "0:v", "-map", "1:a", "-c", "copy", delayed)
        result = json.loads(cli(delayed, "--lang", "en").stdout)
        self.assertAlmostEqual(result["lines"][0]["start"] - ref["lines"][0]["start"], 3, delta=.2)

    def test_muxer_origin_and_long_silent_intro(self):
        shifted = self.directory / "shifted.mkv"
        ffmpeg("-i", DEMO, "-c", "copy", "-output_ts_offset", "7", shifted)
        first = json.loads(cli(shifted, "--lang", "auto").stdout)["lines"][0]
        self.assertAlmostEqual(first["start"], 1.2, delta=.3)
        padded = self.directory / "intro.flac"
        ffmpeg("-i", DEMO, "-af", "adelay=65000:all=1", padded)
        result = json.loads(cli(padded, "--lang", "auto").stdout)
        self.assertEqual(result["lang"], "en")
        self.assertAlmostEqual(result["lines"][0]["start"], 66.2, delta=.3)

    def test_all_exports_preserve_unicode_and_force_is_explicit(self):
        from tools.score import extract_text, normalize
        formats = "srt,ass,lrc,elrc,json,txt"
        def export(*args):
            return subprocess.run([EXE, DEMO, "--lang", "en", "-f", formats, "--out-dir", self.directory,
                                   "--title", "Монгол", *args], capture_output=True, timeout=30)
        self.assertEqual(export().returncode, 0)
        self.assertEqual(len(list(self.directory.iterdir())), 6)
        edited = self.directory / "gaming-clip-demo.txt"
        expected = normalize(extract_text(edited))
        for path in self.directory.iterdir():
            if path.suffix != ".ass":
                self.assertEqual(normalize(extract_text(path)), expected)
        self.assertIn("Монгол", (self.directory / "gaming-clip-demo.lrc").read_text(encoding="utf8"))
        edited.write_text("manual", encoding="utf8")
        self.assertNotEqual(export().returncode, 0)
        self.assertEqual(edited.read_text(), "manual")
        self.assertEqual(export("--force").returncode, 0)
        self.assertEqual(normalize(extract_text(edited)), expected)

    def test_track_selection(self):
        tracks = self.directory / "tracks.mka"
        ffmpeg("-i", DEMO, "-f", "lavfi", "-i", "anullsrc=cl=stereo", "-map", "0:a", "-map", "1:a",
               "-ac:a:0", "1", "-c:a", "aac", "-t", "12", tracks)
        self.assertTrue(json.loads(cli(tracks, "--lang", "auto").stdout)["lines"])
        proc = cli(tracks, "--audio-track", "1", "--lang", "auto", check=False)
        self.assertIn(b"no speech", proc.stderr)
