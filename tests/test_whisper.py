import json
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from webapp import server


class FakePipe:
    """Returns one word per call, timestamped relative to the window start."""

    def __init__(self):
        self.calls = []

    def __call__(self, audio, return_timestamps=None, generate_kwargs=None):
        self.calls.append((len(audio), return_timestamps, generate_kwargs))
        n = len(self.calls)
        return {"chunks": [
            {"text": f" word{n}", "timestamp": (0.0, 1.0)},
            {"text": " end.", "timestamp": (1.0, 2.0)},
            {"text": f" tail{n}", "timestamp": (25.0, 26.0)},  # in the overlap tail of a non-final window
        ]}


class WhisperBackend(unittest.TestCase):
    def test_merge_overlap_removes_repeated_words_and_split_word(self):
        words = [{"text": t, "start": 0, "end": 1, "join": False} for t in "a b c d e".split()]
        new = [{"text": t, "start": 0, "end": 1, "join": False} for t in "d e f".split()]
        self.assertEqual([w["text"] for w in server._merge_overlap_words(words, new)], list("abcdef"))
        split = [{"text": "footsteps", "start": 0, "end": 1, "join": False}]
        new = [{"text": "steps", "start": 0, "end": 1, "join": False}, {"text": "next", "start": 0, "end": 1, "join": False}]
        self.assertEqual([w["text"] for w in server._merge_overlap_words(split, new)], ["footsteps", "next"])

    def test_transcript_windows_are_stitched_and_overlap_tail_dropped(self):
        samples = np.zeros(32 * 16000, dtype=np.float32)
        pipe = FakePipe()
        result = server._whisper_transcript(pipe, samples, "clip", "mn")
        self.assertEqual(len(pipe.calls), 2)
        self.assertEqual(pipe.calls[0][1], "word")
        self.assertIsNone(pipe.calls[0][2])
        words = result["lines"][0]["words"]
        self.assertEqual([w["text"] for w in words], ["word1", "end.", "word2", "end.", "tail2"])
        self.assertEqual(result["lang"], "mn")
        self.assertEqual(result["duration"], 32.0)
        self.assertTrue(all(words[i]["start"] <= words[i + 1]["start"] for i in range(len(words) - 1)))

    def test_generation_config_is_restored_from_model_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "generation_config.json").write_text(json.dumps({
                "_from_model_config": True, "no_timestamps_token_id": 47579, "language": "mn",
                "task": "transcribe", "lang_to_id": {"<|mn|>": 47529},
                "task_to_id": {"transcribe": 47575, "translate": 47574}, "transformers_version": "4.57.6"}))
            pipe = types.SimpleNamespace(model=types.SimpleNamespace(name_or_path=tmp))
            gen = types.SimpleNamespace()
            server._apply_whisper_generation_config(pipe, gen)
            self.assertEqual(gen.no_timestamps_token_id, 47579)
            self.assertEqual(gen.language, "mn")
            self.assertEqual(gen.lang_to_id, {"<|mn|>": 47529})
            self.assertFalse(hasattr(gen, "_from_model_config"))

    def test_backend_routes_mongolian_to_whisper_and_english_to_tinyasr(self):
        old_backend = server.ASR_BACKEND
        old_whisper, old_tiny = server.transcribe_whisper, server._transcribe_tinyasr
        calls = []
        server.ASR_BACKEND = "whisper"
        server.transcribe_whisper = lambda *a, **k: calls.append(("whisper", a[2])) or {"lines": []}
        server._transcribe_tinyasr = lambda *a, **k: calls.append(("tiny", a[2])) or {"lines": [], "lang": a[2] if a[2] != "auto" else "en"}
        try:
            samples = np.zeros(16000, dtype=np.float32)
            path = Path("clip.f32")
            server.transcribe(path, path, "mn", samples=samples)
            server.transcribe(path, path, "en", samples=samples)
            server.transcribe(path, path, "auto", samples=samples)
            self.assertEqual(calls, [("whisper", "mn"), ("tiny", "en"), ("tiny", "auto")])
            calls.clear()
            old_models = server.WHISPER_MODELS[:]
            server.WHISPER_MODELS[:] = ["Blgn94/whisper-large-v3-turbo-mn-lora", "BuzzASR/mongolian"]
            server.transcribe(path, path, "mn", samples=samples, model="BuzzASR/mongolian")
            server.transcribe(path, path, "mn", samples=samples, model="tinyasr")
            self.assertEqual(calls, [("whisper", "mn"), ("tiny", "mn")])
            with self.assertRaises(server.PipelineError):
                server.transcribe(path, path, "mn", samples=samples, model="bogus")
            server.WHISPER_MODELS[:] = old_models
        finally:
            server.ASR_BACKEND = old_backend
            server.transcribe_whisper, server._transcribe_tinyasr = old_whisper, old_tiny


if __name__ == "__main__":
    unittest.main()
