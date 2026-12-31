#!/usr/bin/env python3
"""Squad Transcript — local drag-and-drop gaming-clip transcriber.

A tiny local web app: drop a video/audio clip into the browser, it gets transcribed with TinyASR
(word timestamps, English/Mongolian auto-detected via tinylid) and speaker-diarized with sherpa-onnx
(pyannote segmentation + 3D-Speaker embeddings + clustering), and shown as a speaker-colored,
click-to-seek transcript.

Run:
    python webapp/server.py            # starts http://127.0.0.1:8765/ and opens the browser
    python webapp/server.py --no-browser --port 8765

HTTP API (used by the page):
    POST /api/clips        raw file body, X-Filename: url-encoded name  -> {"id": "..."}
    POST /api/demo         queue the bundled demo clip                  -> {"id": "..."}
    GET  /api/clips/<id>   job status / result JSON
    GET  /media/<id>       uploaded file for the <video>/<audio> player (Range requests supported)
    GET  /api/health       which pieces are available on this machine

Requirements: ffmpeg + ffprobe (on PATH or in tools/ffmpeg/), target/release/tinyasr-mn(.exe) or the prebuilt
bin/win-x64/tinyasr-mn.exe, models/ populated (mn.tzf, en.tzf, tinylid.bin, silero_vad.onnx, tinypar.tpar,
diarization models), and `pip install sherpa-onnx numpy` for speaker detection (without it, transcripts still work).
Run `python bootstrap.py` once to set all of that up automatically.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
WORK = Path(__file__).resolve().parent / "work"
MODELS = ROOT / "models"
_EXE_NAME = "tinyasr-mn.exe" if os.name == "nt" else "tinyasr-mn"
_BUILT_EXE = ROOT / "target" / "release" / _EXE_NAME
_PREBUILT_EXE = ROOT / "bin" / "win-x64" / "tinyasr-mn.exe"
EXE = _BUILT_EXE if _BUILT_EXE.is_file() or not _PREBUILT_EXE.is_file() else _PREBUILT_EXE
DIAR_DIR = MODELS / "diarization"
DIAR_SEG = DIAR_DIR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
DIAR_EMB = DIAR_DIR / "3dspeaker_eres2net_base.onnx"
DEMO = ROOT / "demo" / "gaming-clip-demo.mp4"
_TOOLS_FFMPEG = ROOT / "tools" / "ffmpeg"


def _find_tool(name: str) -> str:
    """ffmpeg/ffprobe from PATH, or the copy bootstrap.py downloads into tools/ffmpeg/."""
    bundled = _TOOLS_FFMPEG / (name + ".exe")
    if bundled.is_file():
        return str(bundled)
    return shutil.which(name) or name


FFMPEG = _find_tool("ffmpeg")
FFPROBE = _find_tool("ffprobe")
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Formats a browser can usually play directly from the uploaded file; anything else gets an H.264/AAC
# preview transcode for the <video> player (the transcript itself always uses the original file).
WEB_SAFE_EXT = {".mp4", ".m4v", ".webm", ".mov", ".mp3", ".wav", ".ogg", ".oga", ".flac", ".m4a", ".aac", ".opus"}
MIME_TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon",
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm",
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg", ".oga": "audio/ogg",
    ".flac": "audio/flac", ".m4a": "audio/mp4", ".aac": "audio/aac", ".opus": "audio/ogg",
}
MAX_UPLOAD = 4 * 1024 ** 3  # 4 GiB

# Settings filled from the command line in main().
LANG = "auto"
THRESHOLD = 0.6      # diarization clustering threshold (higher = fewer speakers)
GAP_BREAK = 0.8      # pause in seconds that starts a new line for the same speaker
THREADS = min(os.cpu_count() or 4, 8)
HOST = "127.0.0.1"
PORT = 8765

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
QUEUE: "queue.Queue[str]" = queue.Queue()
_DIARIZER = None
_DIARIZER_THRESHOLD = None


class PipelineError(Exception):
    """An error whose message is safe and useful to show in the browser."""


# ---------------------------------------------------------------------------------------------------------------
# Job store
# ---------------------------------------------------------------------------------------------------------------

def create_job(jid: str, filename: str, ext: str, dirpath: Path, input_path: Path) -> None:
    job = {
        "id": jid, "filename": filename, "ext": ext, "dir": dirpath, "input": input_path, "playback": None,
        "status": "queued", "stage": "Queued…", "progress": None, "error": None, "result": None,
        "created": time.time(),
    }
    with JOBS_LOCK:
        JOBS[jid] = job
    QUEUE.put(jid)


def set_job(jid: str, **kw) -> None:
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if job is not None:
            job.update(kw)


def snapshot_job(jid: str) -> dict | None:
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if job is None:
            return None
        return {k: v for k, v in job.items() if k not in ("dir", "input", "playback")}


def clean_filename(name: str) -> str:
    name = Path(name.replace("\\", "/")).name  # strip any directory part
    name = "".join(ch for ch in name if ch >= " " and ch not in '<>:"|?*').strip().strip(".")
    return (name or "clip")[:180]


def safe_ext(name: str) -> str:
    ext = Path(name).suffix.lower()
    return ext if re.fullmatch(r"\.[a-z0-9]{1,8}", ext) else ""


# ---------------------------------------------------------------------------------------------------------------
# Pipeline pieces
# ---------------------------------------------------------------------------------------------------------------

def run_cmd(cmd: list[str], timeout: float = 3600, cwd: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, cwd=cwd,
        creationflags=CREATE_NO_WINDOW,
    )


def decode_audio(input_path: Path, out_f32: Path):
    """Decode any audio/video to 16 kHz mono float32 samples with ffmpeg."""
    import numpy as np

    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(input_path),
           "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", str(out_f32)]
    try:
        p = run_cmd(cmd)
    except subprocess.TimeoutExpired:
        raise PipelineError("Timed out while decoding the audio.")
    if p.returncode != 0 or not out_f32.is_file() or out_f32.stat().st_size < 4:
        lines = (p.stderr or p.stdout or "").strip().splitlines()
        detail = lines[-1] if lines else "ffmpeg could not read the file"
        raise PipelineError(f"Could not decode audio from this file ({detail}). Is it a valid video or audio file?")
    samples = np.fromfile(out_f32, dtype="<f4")
    out_f32.unlink(missing_ok=True)
    return samples


def has_video_stream(path: Path) -> bool:
    try:
        p = run_cmd([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_type",
                     "-of", "csv=p=0", str(path)], timeout=60)
        return p.returncode == 0 and "video" in p.stdout
    except Exception:
        return True


def make_preview(input_path: Path, out_mp4: Path) -> bool:
    """Transcode to a browser-friendly H.264/AAC mp4 for the <video> player."""
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(input_path),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out_mp4)]
    try:
        p = run_cmd(cmd, timeout=3600)
        return p.returncode == 0 and out_mp4.is_file() and out_mp4.stat().st_size > 0
    except Exception:
        out_mp4.unlink(missing_ok=True)
        return False


def transcribe(input_path: Path, json_path: Path, lang: str) -> dict:
    """Run tinyasr-mn once on the file and return its JSON transcript (lines + word timings)."""
    if not EXE.is_file():
        raise PipelineError("The recognizer binary is missing. Build it once with 'cargo build --release' in the project folder.")
    cmd = [str(EXE), str(input_path), "--lang", lang, "--model-dir", str(MODELS),
           "-f", "json", "-o", str(json_path), "-q"]
    try:
        p = run_cmd(cmd, timeout=7200, cwd=str(ROOT))
    except subprocess.TimeoutExpired:
        raise PipelineError("Transcription timed out.")
    if p.returncode != 0:
        err = (p.stderr or p.stdout or "").strip()
        err = re.sub(r"^error:\s*", "", err)
        if "no speech was recognized" in err:
            err = "No speech was recognized in this clip (it may be silent, music only, or in a language without a model)."
        elif "could not detect the spoken language" in err:
            err = "No speech could be detected in this clip, so its language could not be identified."
        raise PipelineError(err or f"Transcription failed (exit code {p.returncode}).")
    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise PipelineError(f"Could not read the transcription result: {e}")


def diarize(samples, threshold: float, progress_cb=None) -> list[tuple[float, float, int]]:
    """Speaker diarization with sherpa-onnx. Returns (start, end, speaker) segments sorted by start."""
    global _DIARIZER, _DIARIZER_THRESHOLD
    import sherpa_onnx  # lazy: transcripts still work if sherpa-onnx is not installed

    if _DIARIZER is None or _DIARIZER_THRESHOLD != threshold:
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(DIAR_SEG)),
                num_threads=THREADS),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(DIAR_EMB), num_threads=THREADS),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=threshold),
            min_duration_on=0.3, min_duration_off=0.5)
        _DIARIZER = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        _DIARIZER_THRESHOLD = threshold
    if _DIARIZER.sample_rate != 16000:
        raise RuntimeError(f"unexpected diarization sample rate {_DIARIZER.sample_rate}")

    def cb(done: int, total: int) -> int:
        if progress_cb is not None:
            progress_cb(float(done) / float(total) if total else 0.0)
        return 0

    res = _DIARIZER.process(samples, cb)
    return [(float(r.start), float(r.end), r.speaker) for r in res.sort_by_start_time()]


# ---------------------------------------------------------------------------------------------------------------
# Merging transcript words with speaker turns
# ---------------------------------------------------------------------------------------------------------------

def _turn_text(words: list[dict]) -> str:
    out: list[str] = []
    for i, w in enumerate(words):
        if i > 0 and not w["join"]:
            out.append(" ")
        out.append(w["text"])
    return "".join(out).strip()


def build_turns(lines: list[dict], diar: list[tuple[float, float, int]], gap_break: float = 0.8) -> dict:
    """Assign every recognized word a speaker (max time overlap with diarization), then group words into
    turns: a new turn starts when the speaker changes or when the pause reaches `gap_break` seconds.
    Speakers are renumbered 0..n-1 in order of first appearance."""
    words: list[dict] = []
    for line in lines:
        lw = line.get("words") or []
        if lw:
            for w in lw:
                text = str(w.get("text", ""))
                if not text.strip():
                    continue
                words.append({"text": text, "start": float(w.get("start", 0.0)), "end": float(w.get("end", 0.0)),
                              "join": bool(w.get("join", False))})
        else:
            text = str(line.get("text", "")).strip()
            if text:
                words.append({"text": text, "start": float(line.get("start", 0.0)),
                              "end": float(line.get("end", 0.0)), "join": False})
    if not words:
        return {"turns": [], "speakers": []}

    # 1) speaker per word: largest overlap with a diarization segment, with midpoint / nearest fallbacks
    for w in words:
        ws, we = (w["start"], w["end"]) if w["end"] >= w["start"] else (w["end"], w["start"])
        mid = (ws + we) / 2.0
        best, best_ov = None, 0.0
        for ds, de, spk in diar:
            ov = min(we, de) - max(ws, ds)
            if ov > best_ov:
                best_ov, best = ov, spk
        if best is None:
            for ds, de, spk in diar:
                if ds - 0.2 <= mid <= de + 0.2:
                    best = spk
                    break
        if best is None and diar:
            near = min(diar, key=lambda s: 0.0 if s[0] <= mid <= s[1] else min(abs(mid - s[0]), abs(mid - s[1])))
            dist = 0.0 if near[0] <= mid <= near[1] else min(abs(mid - near[0]), abs(mid - near[1]))
            if dist <= 1.5:
                best = near[2]
        w["speaker"] = best

    # 2) fill words that fell in a gap from their neighbours
    known = [i for i, w in enumerate(words) if w["speaker"] is not None]
    if known:
        first, last = known[0], known[-1]
        for i in range(first - 1, -1, -1):
            words[i]["speaker"] = words[i + 1]["speaker"]
        for i in range(first + 1, last + 1):
            if words[i]["speaker"] is None:
                words[i]["speaker"] = words[i - 1]["speaker"]
        for i in range(last + 1, len(words)):
            words[i]["speaker"] = words[i - 1]["speaker"]

    # 3) group words into turns
    turns: list[dict] = []
    cur: dict | None = None
    for w in words:
        if cur is not None and (w["speaker"] != cur["speaker"] or (w["start"] - cur["_last_end"]) >= gap_break):
            turns.append(cur)
            cur = None
        if cur is None:
            cur = {"speaker": w["speaker"], "start": w["start"], "end": w["end"], "_last_end": w["end"], "words": []}
        cur["words"].append({"text": w["text"], "start": round(w["start"], 3), "end": round(w["end"], 3),
                             "join": w["join"]})
        cur["end"] = max(cur["end"], w["end"])
        cur["_last_end"] = max(cur["_last_end"], w["end"])
    if cur is not None:
        turns.append(cur)

    # 4) renumber speakers by first appearance, compute text and per-speaker stats
    order: list = []
    for t in turns:
        spk = t["speaker"]
        if spk is not None and spk not in order:
            order.append(spk)
    remap = {raw: i for i, raw in enumerate(order)}
    for t in turns:
        t["speaker"] = remap.get(t["speaker"])
        t["text"] = _turn_text(t["words"])
        t.pop("_last_end", None)
        t["start"] = round(t["start"], 3)
        t["end"] = round(t["end"], 3)
    speakers = []
    for i in range(len(order)):
        st = [t for t in turns if t["speaker"] == i]
        speakers.append({
            "index": i,
            "seconds": round(sum(t["end"] - t["start"] for t in st), 2),
            "turns": len(st),
            "words": sum(len(t["words"]) for t in st),
        })
    return {"turns": turns, "speakers": speakers}


# ---------------------------------------------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------------------------------------------

def process_job(jid: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if job is None:
            return
        input_path: Path = job["input"]
        dirpath: Path = job["dir"]
        filename: str = job["filename"]
        ext: str = job["ext"]
    t0 = time.time()
    print(f"[{jid}] {filename}: starting", flush=True)
    try:
        set_job(jid, status="running", stage="Decoding audio…", progress=None)
        samples = decode_audio(input_path, dirpath / "audio.f32")
        audio_duration = len(samples) / 16000.0

        has_video = has_video_stream(input_path)
        playback = None
        if ext not in WEB_SAFE_EXT:
            set_job(jid, stage="Preparing browser preview…", progress=None)
            out_mp4 = dirpath / "playback.mp4"
            if make_preview(input_path, out_mp4):
                playback = out_mp4
                has_video = True
            else:
                out_mp4.unlink(missing_ok=True)
        set_job(jid, playback=playback)

        set_job(jid, stage="Transcribing…", progress=None)
        asr = transcribe(input_path, dirpath / "transcript.json", LANG)

        diar: list[tuple[float, float, int]] = []
        warnings: list[str] = []
        if DIAR_SEG.is_file() and DIAR_EMB.is_file():
            set_job(jid, stage="Detecting speakers…", progress=0.0)
            try:
                diar = diarize(samples, THRESHOLD, lambda f: set_job(jid, progress=round(max(0.0, min(1.0, f)), 4)))
            except ImportError:
                warnings.append("Speaker detection is unavailable because sherpa-onnx is not installed "
                                "(run 'pip install sherpa-onnx numpy'). Showing the transcript without speaker labels.")
            except Exception as e:
                warnings.append(f"Speaker detection failed ({e}). Showing the transcript without speaker labels.")
        else:
            warnings.append("Speaker-detection models are missing from models/diarization/. "
                            "Showing the transcript without speaker labels.")
        del samples

        merged = build_turns(asr.get("lines") or [], diar, GAP_BREAK)
        turns, speakers = merged["turns"], merged["speakers"]
        if not turns:
            raise PipelineError("No speech was recognized in this clip.")
        if not diar and not warnings:
            warnings.append("Speaker detection found no clear voices in this clip; speaker labels are not shown.")

        duration = asr.get("duration")
        if not isinstance(duration, (int, float)) or duration <= 0:
            duration = audio_duration
        result = {
            "id": jid,
            "filename": filename,
            "lang": asr.get("lang") or LANG,
            "duration": round(float(duration), 2),
            "turns": turns,
            "speakers": speakers,
            "words": sum(len(t["words"]) for t in turns),
            "has_video": bool(has_video),
            "has_preview": playback is not None,
            "warnings": warnings,
        }
        set_job(jid, status="done", stage="Done", progress=1.0, result=result)
        print(f"[{jid}] {filename}: done — {len(turns)} lines, {result['words']} words, "
              f"{len(speakers)} speaker(s), {time.time() - t0:.1f}s", flush=True)
    except PipelineError as e:
        set_job(jid, status="error", stage="Failed", error=str(e), progress=None)
        print(f"[{jid}] {filename}: error — {e}", flush=True)
    except Exception as e:  # noqa: BLE001 - surface anything unexpected to the page
        set_job(jid, status="error", stage="Failed", error=f"Unexpected error: {e}", progress=None)
        print(f"[{jid}] {filename}: unexpected error — {e!r}", flush=True)


def worker_loop() -> None:
    while True:
        jid = QUEUE.get()
        try:
            process_job(jid)
        except Exception as e:  # noqa: BLE001 - the worker must never die
            print(f"[{jid}] worker crash: {e!r}", flush=True)
            set_job(jid, status="error", stage="Failed", error=f"Unexpected error: {e}", progress=None)
        finally:
            QUEUE.task_done()


# ---------------------------------------------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "SquadTranscript/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # silence per-request console noise (uploads poll every 300 ms)
        pass

    # -- responses ---------------------------------------------------------------------------------------------

    def _send_json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            return self._send_json({"error": "not found"}, 404)
        data = path.read_bytes()
        ctype = MIME_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _serve_range(self, path: Path, head_only: bool = False) -> None:
        size = path.stat().st_size
        ctype = MIME_TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        start, end, status = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                else:
                    start = max(0, size - int(m.group(2)))
                    end = size - 1
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, size - 1)
                status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if head_only:
            return
        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            try:
                while remaining > 0:
                    chunk = f.read(min(1 << 16, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    # -- GET ---------------------------------------------------------------------------------------------------

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        try:
            if path in ("/", "/index.html"):
                return self._send_file(STATIC / "index.html")
            if path.startswith("/static/"):
                static_root = STATIC.resolve()
                target = (STATIC / path[len("/static/"):]).resolve()
                if target != static_root and static_root not in target.parents:
                    return self._send_json({"error": "not found"}, 404)
                return self._send_file(target)
            if path == "/api/health":
                langs = sorted(p.stem for p in MODELS.glob("*.tzf")
                               if len(p.stem) <= 3 and p.stem.isalpha()) if MODELS.is_dir() else []
                return self._send_json({
                    "ok": True,
                    "engine": EXE.is_file(),
                    "ffmpeg": Path(FFMPEG).is_file() or bool(shutil.which("ffmpeg")),
                    "diarization": DIAR_SEG.is_file() and DIAR_EMB.is_file(),
                    "sherpa_onnx": _have_sherpa(),
                    "demo": DEMO.is_file(),
                    "languages": langs,
                })
            m = re.fullmatch(r"/api/clips/([a-f0-9]{4,32})", path)
            if m:
                snap = snapshot_job(m.group(1))
                if snap is None:
                    return self._send_json({"error": "clip not found"}, 404)
                return self._send_json(snap)
            m = re.fullmatch(r"/media/([a-f0-9]{4,32})", path)
            if m:
                with JOBS_LOCK:
                    job = JOBS.get(m.group(1))
                    target = job.get("playback") or job.get("input") if job else None
                if target is None or not Path(target).is_file():
                    return self._send_json({"error": "clip not found"}, 404)
                return self._serve_range(Path(target))
            return self._send_json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as e:  # noqa: BLE001
            try:
                self._send_json({"error": str(e)}, 500)
            except Exception:
                pass

    def do_HEAD(self):
        path = urllib.parse.urlsplit(self.path).path
        m = re.fullmatch(r"/media/([a-f0-9]{4,32})", path)
        if m:
            with JOBS_LOCK:
                job = JOBS.get(m.group(1))
                target = job.get("playback") or job.get("input") if job else None
            if target is not None and Path(target).is_file():
                try:
                    return self._serve_range(Path(target), head_only=True)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    # -- POST --------------------------------------------------------------------------------------------------

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        try:
            if path == "/api/clips":
                return self._handle_upload()
            if path == "/api/demo":
                return self._handle_demo()
            # drain any body so keep-alive stays in sync
            self._drain_body()
            return self._send_json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as e:  # noqa: BLE001
            try:
                self._send_json({"error": str(e)}, 500)
            except Exception:
                pass

    def _drain_body(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        remaining = min(length, 64 * 1024 * 1024)
        while remaining > 0:
            chunk = self.rfile.read(min(1 << 20, remaining))
            if not chunk:
                break
            remaining -= len(chunk)

    def _handle_upload(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return self._send_json({"error": "the upload is empty"}, 400)
        if length > MAX_UPLOAD:
            self._drain_body()
            return self._send_json({"error": "file is too large (limit 4 GB)"}, 413)
        filename = clean_filename(urllib.parse.unquote(self.headers.get("X-Filename") or "clip"))
        ext = safe_ext(filename)
        jid = secrets.token_hex(6)
        dirpath = WORK / jid
        dirpath.mkdir(parents=True, exist_ok=True)
        input_path = dirpath / f"input{ext}"
        remaining = length
        try:
            with open(input_path, "wb") as out:
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        raise ConnectionError("upload ended before all bytes arrived")
                    out.write(chunk)
                    remaining -= len(chunk)
        except Exception as e:  # noqa: BLE001
            shutil.rmtree(dirpath, ignore_errors=True)
            self.close_connection = True
            return self._send_json({"error": f"Upload failed: {e}"}, 400)
        create_job(jid, filename, ext, dirpath, input_path)
        return self._send_json({"id": jid})

    def _handle_demo(self) -> None:
        self._drain_body()
        if not DEMO.is_file():
            return self._send_json({"error": "demo clip not found (demo/gaming-clip-demo.mp4)"}, 404)
        jid = secrets.token_hex(6)
        dirpath = WORK / jid
        dirpath.mkdir(parents=True, exist_ok=True)
        filename = DEMO.name
        ext = safe_ext(filename)
        input_path = dirpath / f"input{ext}"
        shutil.copyfile(DEMO, input_path)
        create_job(jid, filename, ext, dirpath, input_path)
        return self._send_json({"id": jid})


def _have_sherpa() -> bool:
    try:
        import sherpa_onnx  # noqa: F401
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------

def main() -> int:
    global LANG, THRESHOLD, GAP_BREAK, THREADS, HOST, PORT
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="Local drag-and-drop gaming-clip transcriber (TinyASR + sherpa-onnx).")
    ap.add_argument("--host", default="127.0.0.1", help="listen address [default: 127.0.0.1, local only]")
    ap.add_argument("--port", type=int, default=8765, help="port [default: 8765]")
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser automatically")
    ap.add_argument("--lang", default="auto", help="language code (en, mn, ...) or 'auto' [default: auto]")
    ap.add_argument("--threshold", type=float, default=0.6,
                    help="diarization clustering threshold, higher = fewer speakers [default: 0.6]")
    ap.add_argument("--gap", type=float, default=0.8,
                    help="pause in seconds that starts a new line for the same speaker [default: 0.8]")
    ap.add_argument("--threads", type=int, default=min(os.cpu_count() or 4, 8),
                    help="CPU threads for speaker detection [default: min(cores, 8)]")
    args = ap.parse_args()
    LANG, THRESHOLD, GAP_BREAK, THREADS, HOST, PORT = args.lang, args.threshold, args.gap, args.threads, args.host, args.port

    WORK.mkdir(parents=True, exist_ok=True)
    for child in WORK.iterdir():  # temp output of previous runs (old media/job ids are not served anyway)
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)

    threading.Thread(target=worker_loop, name="worker", daemon=True).start()

    url_host = "127.0.0.1" if HOST in ("0.0.0.0", "::") else HOST
    url = f"http://{url_host}:{PORT}/"
    langs = sorted(p.stem for p in MODELS.glob("*.tzf") if len(p.stem) <= 3 and p.stem.isalpha()) if MODELS.is_dir() else []
    sherpa_ok = _have_sherpa()
    diar_ok = sherpa_ok and DIAR_SEG.is_file() and DIAR_EMB.is_file()
    print("Squad Transcript — local gaming clip transcriber", flush=True)
    print(f"  page        : {url}", flush=True)
    print(f"  recognizer  : {EXE if EXE.is_file() else 'MISSING - run: python bootstrap.py'}", flush=True)
    print(f"  language    : {LANG}" + (f" (candidates: {', '.join(langs) or 'none'})" if LANG == "auto" else ""), flush=True)
    if diar_ok:
        print("  speakers    : sherpa-onnx diarization ready", flush=True)
    elif not sherpa_ok:
        print("  speakers    : OFF - sherpa-onnx not installed (pip install sherpa-onnx numpy)", flush=True)
    else:
        print("  speakers    : OFF - models/diarization/*.onnx missing", flush=True)
    print(f"  demo clip   : {'demo/gaming-clip-demo.mp4' if DEMO.is_file() else 'not found'}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    try:
        server = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as e:
        print(f"\nCould not listen on {HOST}:{PORT} — {e}\nIs another copy already running? Try: python webapp/server.py --port {PORT + 1}",
              file=sys.stderr)
        return 1
    server.daemon_threads = True

    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
