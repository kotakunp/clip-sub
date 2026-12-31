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
import base64
import contextlib
import importlib.util
import signal
import json
import math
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

if __package__:
    from . import runtime
    from .workspace import workspace
else:
    import runtime
    from workspace import workspace

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
WORK_ROOT = Path(os.environ.get("CLIP_WORK_ROOT", Path(__file__).resolve().parent / "work"))
WORK = WORK_ROOT
MODELS = ROOT / "models"
EXE = runtime.engine()
HEALTH = {}
# Read once and do not pass deployment credentials to child processes.
PASSWORD = os.environ.pop("CLIP_PASSWORD", "")
# "tinyasr" (fast, tiny) or "whisper" (larger Mongolian Whisper fine-tune via transformers).
ASR_BACKEND = (os.environ.get("CLIP_ASR_BACKEND") or "tinyasr").strip().lower()
WHISPER_MODEL = os.environ.get("CLIP_WHISPER_MODEL") or "Blgn94/whisper-large-v3-turbo-mn-lora"
WHISPER_MODELS: list[str] = []
for _m in (os.environ.get("CLIP_WHISPER_MODELS") or "").split(","):
    _m = _m.strip()
    if _m and _m not in WHISPER_MODELS:
        WHISPER_MODELS.append(_m)
if WHISPER_MODEL not in WHISPER_MODELS:
    WHISPER_MODELS.insert(0, WHISPER_MODEL)
MODEL_LABELS = {
    "Blgn94/whisper-large-v3-turbo-mn-lora": "Whisper turbo — Mongolian (fast)",
    "BuzzASR/mongolian": "BuzzASR large-v3 — Mongolian (accurate)",
}
MEDIA_INPUT = ["-protocol_whitelist", "file,pipe", "-format_whitelist",
               "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,asf,flv,mp3,wav,flac,ogg,aac,opus,aiff,ac3,ape,wv,caf,amr"]
DIAR_DIR = MODELS / "diarization"
DIAR_SEG = DIAR_DIR / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
DIAR_EMB = DIAR_DIR / "3dspeaker_eres2net_base.onnx"
DEMO = ROOT / "demo" / "gaming-clip-demo.mp4"
_TOOLS_FFMPEG = ROOT / "tools" / "ffmpeg"


def _find_tool(name: str) -> str:
    """ffmpeg/ffprobe from PATH, or the copy bootstrap.py downloads into tools/ffmpeg/."""
    bundled = _TOOLS_FFMPEG / (name + ".exe")
    if os.name == "nt" and bundled.is_file() and not shutil.which(name):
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
MAX_SECONDS = int(os.getenv("CLIP_MAX_SECONDS", "3600"))
MAX_UPLOAD = int(os.getenv("CLIP_MAX_UPLOAD_MB", "4096")) * 1024**2
MAX_TOTAL = int(os.getenv("CLIP_DISK_MB", "8192")) * 1024**2
MAX_PREVIEW = int(os.getenv("CLIP_PREVIEW_MB", "256")) * 1024**2
MAX_JOBS = int(os.getenv("CLIP_MAX_JOBS", "8"))
RETENTION = int(os.getenv("CLIP_RETENTION_SECONDS", "3600"))
# One worker. Leave room for its PCM, preview, transcript and mux overhead.
SCRATCH = (MAX_SECONDS + 1) * 64000 + MAX_PREVIEW + 64 * 1024**2
RESERVED = {}
CURRENT = threading.local()
STOP = threading.Event()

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
_WHISPER_PIPES: dict[str, object] = {}
_WHISPER_LOCK = threading.Lock()
WHISPER_WINDOW = 28.0  # seconds of audio per Whisper pass (below Whisper's 30 s training length)
WHISPER_HOP = 24.0     # step between passes; the 4 s overlap is stitched by matching words
# Default large-v3 alignment heads, used when a fine-tune's generation_config omits them.
WHISPER_LARGE_V3_HEADS = [[7, 0], [10, 17], [12, 18], [13, 12], [16, 1],
                          [17, 14], [19, 11], [21, 4], [24, 1], [25, 6]]


class PipelineError(Exception):
    """An error whose message is safe and useful to show in the browser."""


# ---------------------------------------------------------------------------------------------------------------
# Job store
# ---------------------------------------------------------------------------------------------------------------

def reserve(size: int) -> str | None:
    """Reserve space before accepting any bytes, including simultaneous uploads."""
    with JOBS_LOCK:
        active = len(RESERVED) + sum(j["status"] not in ("done", "error") for j in JOBS.values())
        used = sum(RESERVED.values()) + sum(j["size"] for j in JOBS.values())
        if (active >= MAX_JOBS or len(JOBS) + len(RESERVED) >= 256 or used + size + SCRATCH > MAX_TOTAL
                or shutil.disk_usage(WORK).free < sum(RESERVED.values()) + size + SCRATCH):
            return None
        jid = secrets.token_hex(16)
        RESERVED[jid] = size
        return jid


def discard(jid, *, expired_before=None):
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if job is None:
            return False
        if expired_before is not None and (job["busy"] or job["readers"] or job["touched"] > expired_before
                                           or job["status"] not in ("done", "error", "select")):
            return False
        job["cancel"].set()
        if job["busy"] or job["readers"]:
            return True
        JOBS.pop(jid)
    shutil.rmtree(job["dir"], ignore_errors=True)
    return True


def expire():
    with JOBS_LOCK:
        ids = list(JOBS)
    for jid in ids:
        discard(jid, expired_before=time.time() - RETENTION)


def janitor():
    while not STOP.wait(min(30, RETENTION)):
        expire()


@contextlib.contextmanager
def media(jid):
    with JOBS_LOCK:
        job = JOBS.get(jid)
        if job and not job["cancel"].is_set() and job["status"] == "done":
            job["readers"] += 1
            target = job["playback"] or job["input"]
        else:
            target = None
    try:
        yield target
    finally:
        if target:
            with JOBS_LOCK:
                job["readers"] -= 1
                job["touched"] = time.time()
            if job["cancel"].is_set():
                discard(jid)


def create_job(jid: str, filename: str, ext: str, dirpath: Path, input_path: Path, **options) -> None:
    job = {
        "id": jid, "filename": filename, "ext": ext, "dir": dirpath, "input": input_path, "playback": None,
        "status": "queued", "stage": "Queued…", "progress": None, "error": None, "result": None,
        "created": time.time(), "touched": time.time(), "size": input_path.stat().st_size,
        "busy": False, "readers": 0, "cancel": threading.Event(), "lang": LANG, "hotwords": [], "track": 0, **options,
    }
    with JOBS_LOCK:
        RESERVED.pop(jid, None)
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
        if job is None or job["cancel"].is_set():
            return None
        job["touched"] = time.time()
        return {k: v for k, v in job.items() if k not in ("dir", "input", "playback", "probe", "hotwords", "cancel", "busy", "size", "touched", "readers")}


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
    cancel = getattr(CURRENT, "cancel", None)
    deadline = time.monotonic() + timeout
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                          text=True, encoding="utf-8", errors="replace", cwd=cwd,
                          creationflags=CREATE_NO_WINDOW) as proc:
        while True:
            if STOP.is_set() or (cancel and cancel.is_set()) or time.monotonic() >= deadline:
                proc.kill()
                proc.communicate()
                if STOP.is_set() or (cancel and cancel.is_set()):
                    raise PipelineError("Cancelled")
                raise subprocess.TimeoutExpired(cmd, timeout)
            try:
                out, err = proc.communicate(timeout=.5)
                return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
            except subprocess.TimeoutExpired:
                continue


def probe_media(path: Path) -> dict:
    p = run_cmd([FFPROBE, "-v", "error", *MEDIA_INPUT,
                 "-show_entries", "format=duration,start_time:stream=index,codec_type,codec_name,channels,start_time:"
                 "stream_tags=language,title:stream_disposition=attached_pic", "-of", "json", str(path)], timeout=60)
    if p.returncode:
        raise PipelineError("Could not read this media file.")
    data = json.loads(p.stdout)
    streams = data.get("streams", [])
    audio = [x for x in streams if x["codec_type"] == "audio"]
    if not audio:
        raise PipelineError("The file has no audio track.")
    video = next((x for x in streams if x["codec_type"] == "video"
                  and not x.get("disposition", {}).get("attached_pic")), None)
    duration = float(data.get("format", {}).get("duration", 0))
    if not math.isfinite(duration) or duration > MAX_SECONDS:
        raise PipelineError(f"Clip exceeds the {MAX_SECONDS} second limit.")
    return {"audio": audio, "video": video}


def decode_audio(input_path: Path, out_f32: Path, track=0):
    # Insert silence before delayed audio on the same timeline as the preview.
    import numpy as np
    cmd = [FFMPEG, "-nostdin", "-v", "error", "-y", *MEDIA_INPUT,
           "-i", str(input_path), "-map", f"0:a:{track}", "-vn", "-ac", "1",
           "-af", "aresample=16000:async=1:first_pts=0", "-t", str(MAX_SECONDS + 1),
           "-f", "f32le", str(out_f32)]
    p = run_cmd(cmd)
    if p.returncode or not out_f32.exists() or out_f32.stat().st_size < 4:
        raise PipelineError("Could not decode the selected audio track.")
    if out_f32.stat().st_size > MAX_SECONDS * 64000:
        raise PipelineError(f"Clip exceeds the {MAX_SECONDS} second limit.")
    return np.memmap(out_f32, dtype="<f4", mode="r")


def make_preview(input_path: Path, output: Path, video: dict | None, track: int):
    cmd = [FFMPEG, "-nostdin", "-v", "error", "-y", *MEDIA_INPUT, "-i", str(input_path)]
    if video:
        cmd += ["-map", f"0:{video['index']}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"]
    cmd += ["-map", f"0:a:{track}", "-af", "aresample=async=1:first_pts=0", "-c:a", "aac",
            "-b:a", "128k", "-t", str(MAX_SECONDS + 1), "-fs", str(MAX_PREVIEW), "-movflags", "+faststart", str(output)]
    if run_cmd(cmd).returncode or not output.exists() or not 0 < output.stat().st_size < MAX_PREVIEW:
        output.unlink(missing_ok=True)
        raise PipelineError("Could not prepare a preview of the selected audio track.")


def _transcribe_tinyasr(input_path: Path, json_path: Path, lang: str, hotwords=()) -> dict:
    """Run tinyasr-mn once on the file and return its JSON transcript (lines + word timings)."""
    if not EXE.is_file():
        raise PipelineError("The recognizer binary is missing. Build it once with 'cargo build --release' in the project folder.")
    cmd = [str(EXE), str(input_path), "--threads", str(THREADS), "--pcm-f32", "--lang", lang, "--model-dir", str(MODELS),
           "-f", "json", "-o", str(json_path), "-q"]
    for word in hotwords:
        cmd.extend(["--hotword", word])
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


def _whisper_available() -> bool:
    return (importlib.util.find_spec("transformers") is not None and
            importlib.util.find_spec("torch") is not None)


def _model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id.rstrip("/").split("/")[-1])


def _whisper_pipe(model_id: str | None = None):
    """Lazily load a Hugging Face Whisper model (cached per model id for the process)."""
    model_id = model_id or WHISPER_MODEL
    pipe = _WHISPER_PIPES.get(model_id)
    if pipe is not None:
        return pipe
    with _WHISPER_LOCK:
        pipe = _WHISPER_PIPES.get(model_id)
        if pipe is not None:
            return pipe
        try:
            import torch
            from transformers import pipeline
        except ImportError as e:
            raise PipelineError("The Whisper backend is not installed. Run 'pip install -r requirements-whisper.txt' "
                                "or switch CLIP_ASR_BACKEND back to tinyasr.") from e
        torch.set_num_threads(max(1, THREADS))
        try:
            pipe = pipeline("automatic-speech-recognition", model=model_id, dtype=torch.float32)
            gen = pipe.model.generation_config
            _apply_whisper_generation_config(pipe, gen, model_id)
            if not getattr(gen, "alignment_heads", None):
                cfg = pipe.model.config
                if getattr(cfg, "d_model", 0) == 1280 and getattr(cfg, "decoder_layers", 0) == 32:
                    gen.alignment_heads = WHISPER_LARGE_V3_HEADS
            _WHISPER_PIPES[model_id] = pipe
        except Exception as e:
            raise PipelineError(f"Could not load the Whisper model '{model_id}': {e}") from e
    return _WHISPER_PIPES[model_id]


def _apply_whisper_generation_config(pipe, gen, model_id: str | None = None) -> None:
    """Restore generation_config.json fields that Transformers drops when `_from_model_config` is set.

    Some fine-tunes (e.g. BuzzASR/mongolian) ship `_from_model_config: true`; Transformers 5 then loads an
    almost-empty generation config missing `no_timestamps_token_id`, `lang_to_id`, etc. Re-read the source JSON.
    """
    try:
        model_id = model_id or getattr(pipe.model, "name_or_path", None) or WHISPER_MODEL
        model_path = Path(model_id)
        path = model_path / "generation_config.json" if model_path.is_dir() else None
        if path is None or not path.is_file():
            from huggingface_hub import hf_hub_download
            try:
                path = Path(hf_hub_download(model_id, "generation_config.json", local_files_only=True))
            except Exception:
                path = Path(hf_hub_download(model_id, "generation_config.json"))
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    for key, value in raw.items():
        if key.startswith("_") or key == "transformers_version":
            continue
        try:
            setattr(gen, key, value)
        except Exception:
            pass


_WORD_PUNCT = ",.!?;:%)]}»”’…"


def _merge_overlap_words(kept: list[dict], new: list[dict]) -> list[dict]:
    """Drop words at the start of `new` that repeat the end of `kept` (from a window overlap)."""
    if not kept or not new:
        return kept + new
    norm_a = [re.sub(r"\W+", "", w["text"].lower(), flags=re.UNICODE) for w in kept[-24:]]
    norm_b = [re.sub(r"\W+", "", w["text"].lower(), flags=re.UNICODE) for w in new[:24]]
    best = 0
    for size in range(min(len(norm_a), len(norm_b), 20), 0, -1):
        if norm_a[-size:] == norm_b[:size]:
            best = size
            break
    if best == 0 and norm_a and norm_b and len(norm_b[0]) >= 3 and norm_a[-1].endswith(norm_b[0]):
        return kept + new[1:]  # the window cut a word in half
    return kept + new[best:]


def _whisper_transcript(pipe, samples, filename: str, lang: str, hotwords=()) -> dict:
    import numpy as np
    total = len(samples) / 16000.0
    generate_kwargs = {}
    if hotwords:
        try:
            import torch
            tokenizer = getattr(pipe, "tokenizer", None)
            if tokenizer is not None and hasattr(tokenizer, "get_prompt_ids"):
                ids = tokenizer.get_prompt_ids(" ".join(hotwords))
                device = getattr(pipe, "device", None)
                generate_kwargs["prompt_ids"] = torch.as_tensor(
                    ids, dtype=torch.long, device=device if isinstance(device, torch.device) else None)
        except Exception:
            generate_kwargs.pop("prompt_ids", None)
    words: list[dict] = []
    pos = 0.0
    cancel = getattr(CURRENT, "cancel", None)
    while pos < total:
        if STOP.is_set() or (cancel and cancel.is_set()):
            raise PipelineError("Cancelled")
        end = min(total, pos + WHISPER_WINDOW)
        audio = np.asarray(samples[int(pos * 16000):int(end * 16000)], dtype=np.float32)
        kwargs = {"return_timestamps": "word"}
        if generate_kwargs:
            kwargs["generate_kwargs"] = generate_kwargs
        try:
            out = pipe(audio, **kwargs)
        except Exception as e:
            raise PipelineError(f"Whisper transcription failed: {e}") from e
        new_words: list[dict] = []
        for chunk in out.get("chunks") or []:
            core = str(chunk.get("text", "")).strip()
            if not core:
                continue
            ts = chunk.get("timestamp") or (None, None)
            start = max(pos, pos + float(ts[0] if ts[0] is not None else 0.0))
            finish = pos + float(ts[1] if ts[1] is not None else (ts[0] if ts[0] is not None else 0.0))
            if finish < start:
                finish = start
            if end < total and start >= pos + WHISPER_HOP:
                continue  # overlap tail; the next window transcribes this speech with fresh context
            new_words.append({"text": core, "start": round(start, 3), "end": round(finish, 3),
                              "join": core[0] in _WORD_PUNCT})
        words = _merge_overlap_words(words, new_words)
        if end >= total:
            break
        pos += WHISPER_HOP
    if not words:
        raise PipelineError("No speech was recognized in this clip (it may be silent, music only, or unclear).")
    lines = [{"start": words[0]["start"], "end": words[-1]["end"],
              "text": " ".join(w["text"] for w in words), "words": words}]
    return {"file": filename, "lang": lang, "duration": round(total, 2), "lines": lines}


def transcribe_whisper(samples, filename: str, lang: str, hotwords=(), model: str | None = None) -> dict:
    if not _whisper_available():
        raise PipelineError("The Whisper backend is not installed. Run 'pip install -r requirements-whisper.txt' "
                            "or switch CLIP_ASR_BACKEND back to tinyasr.")
    pipe = _whisper_pipe(model)
    return _whisper_transcript(pipe, samples, filename, lang, hotwords)


def transcribe(input_path: Path, json_path: Path, lang: str, hotwords=(), samples=None, model: str | None = None) -> dict:
    """Transcribe with TinyASR or a Whisper model; `model` picks the engine/model for this job."""
    selected = (model or "auto").strip() or "auto"
    if selected not in {"auto", "tinyasr", *WHISPER_MODELS}:
        raise PipelineError("Unknown ASR model.")

    def tiny() -> dict:
        result = _transcribe_tinyasr(input_path, json_path, lang, hotwords)
        result["model"] = "tinyasr"
        return result

    def whisper(whisper_model: str) -> dict:
        nonlocal samples
        if samples is None:
            import numpy as np
            samples = np.memmap(input_path, dtype="<f4", mode="r")
        result = transcribe_whisper(samples, input_path.name, "mn", hotwords, model=whisper_model)
        result["model"] = whisper_model
        return result

    if selected == "tinyasr":
        return tiny()
    if selected == "auto":
        if ASR_BACKEND != "whisper":
            return tiny()
        whisper_model = WHISPER_MODEL
    else:
        whisper_model = selected
    if lang == "mn":
        return whisper(whisper_model)
    if lang == "auto":
        try:
            detected = tiny()
        except PipelineError:
            # TinyASR may give up on hard audio; let Whisper try Mongolian.
            return whisper(whisper_model)
        if str(detected.get("lang") or "").lower() == "mn":
            return whisper(whisper_model)
        return detected
    return tiny()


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
        event = getattr(CURRENT, "cancel", None)
        return int(STOP.is_set() or (event is not None and event.is_set()))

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

    # Sweep in time order while retaining transcript order and deterministic overlap ties.
    segments = sorted(diar, key=lambda seg: seg[0])
    active = []
    cursor = 0
    for w in sorted(words, key=lambda w: min(w["start"], w["end"])):
        ws, we = sorted((w["start"], w["end"]))
        mid = (ws + we) / 2
        while cursor < len(segments) and segments[cursor][0] <= we + 1.5:
            active.append(segments[cursor])
            cursor += 1
        active = [seg for seg in active if seg[1] >= ws - 1.5]
        best, overlap = None, 0.
        for ds, de, speaker in active:
            amount = min(we, de) - max(ws, ds)
            if amount > overlap:
                best, overlap = speaker, amount
        if best is None:
            nearby = [(max(ds - mid, mid - de, 0.), speaker) for ds, de, speaker in active]
            if nearby:
                distance = min(d for d, _ in nearby)
                matches = {speaker for d, speaker in nearby if d <= distance + .01}
                if distance <= 1.5 and len(matches) == 1:
                    best = matches.pop()
        w["speaker"] = best

    # Group words into turns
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

    # Renumber speakers by first appearance, compute text and per-speaker stats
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
        if not job or job["cancel"].is_set():
            return
        job["busy"] = True
        CURRENT.cancel = job["cancel"]
    try:
        _process_job(jid)
    finally:
        del CURRENT.cancel
        root = job["dir"]
        for name in ("audio.f32", "transcript.json"):
            with contextlib.suppress(OSError):
                (root / name).unlink(missing_ok=True)
        with JOBS_LOCK:
            with contextlib.suppress(OSError):
                job["size"] = sum(p.stat().st_size for p in root.iterdir() if p.is_file())
            job["touched"] = time.time()
            job["busy"] = False
        if job["cancel"].is_set():
            discard(jid)


def _process_job(jid: str) -> None:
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
        probe = job.get("probe") or probe_media(input_path)
        audio, video = probe["audio"], probe["video"]
        track = job["track"]
        if len(audio) > 1 and track is None:
            tracks = []
            for i, stream in enumerate(audio):
                tags = stream.get("tags", {})
                name = tags.get("title") or tags.get("language") or stream.get("codec_name", "Audio")
                tracks.append(f"{i+1} · {name} ({stream.get('channels', '?')} channels)")
            set_job(jid, status="select", stage="Choose audio track", tracks=tracks, probe=probe)
            return
        track = track or 0
        if not 0 <= track < len(audio):
            raise PipelineError("Audio track is out of range.")
        pcm = dirpath / "audio.f32"
        samples = decode_audio(input_path, pcm, track)
        audio_duration = len(samples) / 16000.0

        has_video = video is not None
        playback = None
        if (ext not in WEB_SAFE_EXT or len(audio) > 1 or
                (video and video["codec_name"] not in {"h264", "vp8", "vp9", "av1"}) or
                (not video and ext in {".mp4", ".m4v", ".mov", ".webm"})):
            set_job(jid, stage="Preparing browser preview…", progress=None)
            playback = dirpath / ("playback.mp4" if video else "playback.m4a")
            make_preview(input_path, playback, video, track)
        set_job(jid, playback=playback)
        set_job(jid, stage="Transcribing…", progress=None)
        asr = transcribe(pcm, dirpath / "transcript.json", job["lang"], job["hotwords"], samples=samples, model=job.get("model"))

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
        model_id = str(asr.get("model") or job.get("model") or "auto")
        result = {
            "id": jid,
            "filename": filename,
            "lang": asr.get("lang") or job["lang"],
            "automatic": job["lang"] == "auto", "track": track,
            "model": model_id,
            "model_label": "TinyASR" if model_id == "tinyasr" else _model_label(model_id),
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
    while not STOP.is_set():
        try:
            jid = QUEUE.get(timeout=.5)
        except queue.Empty:
            continue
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
    timeout = 60

    def parse_request(self):
        if not super().parse_request():
            return False
        if self.command == "GET" and self.path == "/healthz":
            return True
        if PASSWORD:
            expected = b"Basic " + base64.b64encode(("clip:" + PASSWORD).encode())
            if not secrets.compare_digest(self.headers.get("Authorization", "").encode(), expected):
                self.close_connection = True
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="Clip-sub", charset="UTF-8"')
                self.send_header("Content-Length", "0")
                self.end_headers()
                return False
        if self.command in {"POST", "DELETE"}:
            origin = self.headers.get("Origin")
            if (origin and urllib.parse.urlsplit(origin).netloc != self.headers.get("Host")) or self.headers.get("Sec-Fetch-Site") == "cross-site":
                self.send_error(403)
                return False
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) > 1:
                self.send_error(400)
                return False
        return True

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        super().end_headers()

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
            if path == "/healthz":
                ready = bool(HEALTH.get("ok")) and not STOP.is_set()
                return self._send_json({"ok": ready}, 200 if ready else 503)
            if path in ("/", "/index.html"):
                return self._send_file(STATIC / "index.html")
            if path.startswith("/static/"):
                static_root = STATIC.resolve()
                target = (STATIC / path[len("/static/"):]).resolve()
                if target != static_root and static_root not in target.parents:
                    return self._send_json({"error": "not found"}, 404)
                return self._send_file(target)
            if path == "/api/health":
                return self._send_json(HEALTH)
            m = re.fullmatch(r"/api/clips/([a-f0-9]{4,32})", path)
            if m:
                snap = snapshot_job(m.group(1))
                if snap is None:
                    return self._send_json({"error": "clip not found"}, 404)
                return self._send_json(snap)
            m = re.fullmatch(r"/media/([a-f0-9]{4,32})", path)
            if m:
                with media(m[1]) as target:
                    if target is None or not target.is_file():
                        return self._send_json({"error": "clip not found"}, 404)
                    return self._serve_range(target)
            return self._send_json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as e:  # noqa: BLE001
            try:
                self._send_json({"error": "Server error"}, 500)
            except Exception:
                pass

    def do_HEAD(self):
        path = urllib.parse.urlsplit(self.path).path
        m = re.fullmatch(r"/media/([a-f0-9]{4,32})", path)
        if m:
            with media(m[1]) as target:
                if target and target.is_file():
                    return self._serve_range(target, head_only=True)
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    # -- POST --------------------------------------------------------------------------------------------------

    def do_DELETE(self):
        match = re.fullmatch(r"/api/clips/([a-f0-9]{4,32})", self.path)
        self.close_connection = True
        if match and discard(match[1]):
            return self._send_json({"deleted": True})
        return self._send_json({"error": "clip not found"}, 404)

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        try:
            match = re.fullmatch(r"/api/clips/([a-f0-9]{4,32})/track/([0-9]{1,4})", path)
            if match:
                self._drain_body()
                jid, track = match[1], int(match[2])
                with JOBS_LOCK:
                    job = JOBS.get(jid)
                    valid = job and job["status"] == "select" and track < len(job["tracks"])
                    if valid:
                        job.update(status="queued", stage="Queued…", track=track)
                if not valid:
                    return self._send_json({"error": "Invalid track or job state"}, 409)
                QUEUE.put(jid)
                return self._send_json({"id": jid})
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
                self._send_json({"error": "Server error"}, 500)
            except Exception:
                pass

    def _drain_body(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length > 65536 or length < 0:
            self.close_connection = True
            return
        remaining = length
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
            self.close_connection = True
            return self._send_json({"error": "the upload is empty"}, 400)
        if length > MAX_UPLOAD:
            self.close_connection = True
            return self._send_json({"error": f"File exceeds {MAX_UPLOAD // 1024**2} MiB"}, 413)
        lang = self.headers.get("X-Language") or LANG
        hotwords = [w.strip() for w in urllib.parse.unquote(self.headers.get("X-Hotwords", "")).split(",") if w.strip()]
        model = (self.headers.get("X-Model") or "auto").strip() or "auto"
        allowed_models = {"auto", "tinyasr", *WHISPER_MODELS}
        if (lang != LANG and lang not in ("auto", "en", "mn")) or model not in allowed_models or len(hotwords) > 32 or any(len(w)>80 or "\x00" in w for w in hotwords):
            self.close_connection = True
            return self._send_json({"error": "Invalid language, model or hotwords (32 phrases, 80 characters each)."}, 400)
        filename = clean_filename(urllib.parse.unquote(self.headers.get("X-Filename") or "clip"))
        ext = safe_ext(filename)
        return self._store(filename, ext, length, lang=lang, hotwords=hotwords, model=model,
                           track=None if self.headers.get("X-Choose-Track") == "1" else 0)

    def _store(self, filename, ext, length, demo=False, **options):
        expire()
        jid = reserve(length)
        if not jid:
            self.close_connection = True
            return self._send_json({"error": "Queue or storage full. Delete a clip or retry later."}, 429)
        dirpath = WORK / jid
        try:
            dirpath.mkdir()
            path = dirpath / f"input{ext}"
            if demo:
                shutil.copyfile(DEMO, path)
            else:
                with path.open("xb") as out:
                    while length:
                        chunk = self.rfile.read(min(1 << 20, length))
                        if not chunk:
                            raise ConnectionError("upload interrupted")
                        out.write(chunk)
                        length -= len(chunk)
            create_job(jid, filename, ext, dirpath, path, **options)
        except Exception:
            with JOBS_LOCK:
                RESERVED.pop(jid, None)
            shutil.rmtree(dirpath, ignore_errors=True)
            self.close_connection = True
            return self._send_json({"error": "Upload failed or was interrupted."}, 400)
        return self._send_json({"id": jid})

    def _handle_demo(self) -> None:
        self._drain_body()
        if not DEMO.is_file():
            return self._send_json({"error": "demo clip not found (demo/gaming-clip-demo.mp4)"}, 404)
        return self._store(DEMO.name, DEMO.suffix, DEMO.stat().st_size, demo=True)


def readiness():
    try:
        import numpy
        numpy_ok = bool(numpy.__version__)
    except Exception:
        numpy_ok = False
    langs = sorted(p.stem for p in MODELS.glob("*.tzf") if p.stem.isalpha() and len(p.stem) <= 3)
    engine = runtime.engine_ready(EXE)
    ffmpeg = runtime.runnable(FFMPEG) and runtime.runnable(FFPROBE)
    models = bool(langs and (MODELS / "silero_vad.onnx").is_file() and
                  ((MODELS / "tinylid.bin").is_file() if LANG == "auto" else LANG in langs))
    whisper_ok = _whisper_available()
    backend_ok = whisper_ok if ASR_BACKEND == "whisper" else True
    return {"hosted": HOST not in ("127.0.0.1", "localhost", "::1"),
            "ok": engine and ffmpeg and numpy_ok and models and backend_ok,
            "engine": engine, "ffmpeg": ffmpeg, "numpy": numpy_ok, "models": models, "languages": langs,
            "asr": ASR_BACKEND, "whisper": whisper_ok,
            "whisper_model": WHISPER_MODEL if ASR_BACKEND == "whisper" else None,
            "whisper_models": [
                {"id": m, "label": _model_label(m)} for m in WHISPER_MODELS
            ] if ASR_BACKEND == "whisper" else [],
            "demo": DEMO.is_file(), "retention": RETENTION, "max_upload": MAX_UPLOAD,
            "sherpa_onnx": _have_sherpa(), "diarization": DIAR_SEG.is_file() and DIAR_EMB.is_file()}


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
    global LANG, THRESHOLD, GAP_BREAK, THREADS, HOST, PORT, WORK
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
    ap.add_argument("--threads", type=int, default=int(os.getenv("CLIP_THREADS", min(os.cpu_count() or 4, 8))),
                    help="CPU threads for speaker detection [default: min(cores, 8)]")
    args = ap.parse_args()
    LANG, THRESHOLD, GAP_BREAK, THREADS, HOST, PORT = args.lang, args.threshold, args.gap, args.threads, args.host, args.port

    if ASR_BACKEND not in ("tinyasr", "whisper"):
        ap.error("CLIP_ASR_BACKEND must be 'tinyasr' or 'whisper'")
    if HOST not in ("127.0.0.1", "localhost", "::1") and not PASSWORD:
        ap.error("Set CLIP_PASSWORD before binding outside localhost")
    if not (math.isfinite(GAP_BREAK) and GAP_BREAK >= 0 and 0 < THRESHOLD <= 1 and THREADS > 0):
        ap.error("invalid gap, threshold or thread count")
    if min(MAX_JOBS, MAX_SECONDS, MAX_UPLOAD, MAX_PREVIEW, RETENTION) <= 0 or MAX_TOTAL <= SCRATCH:
        ap.error("invalid resource limits or insufficient CLIP_DISK_MB for one worker")
    try:
        server = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as e:
        print(f"\nCould not listen on {HOST}:{PORT} — {e}\nIs another copy already running? Try: python webapp/server.py --port {PORT + 1}",
              file=sys.stderr)
        return 1
    server.daemon_threads = True

    url_host = "127.0.0.1" if HOST in ("0.0.0.0", "::") else HOST
    url = f"http://{url_host}:{PORT}/"
    langs = sorted(p.stem for p in MODELS.glob("*.tzf") if len(p.stem) <= 3 and p.stem.isalpha()) if MODELS.is_dir() else []
    HEALTH.update(readiness())
    sherpa_ok = HEALTH["sherpa_onnx"]
    diar_ok = sherpa_ok and DIAR_SEG.is_file() and DIAR_EMB.is_file()
    print("Squad Transcript — local gaming clip transcriber", flush=True)
    print(f"  page        : {url}", flush=True)
    print(f"  recognizer  : {EXE if HEALTH['engine'] else 'MISSING - run: python bootstrap.py'}", flush=True)
    if ASR_BACKEND == "whisper":
        print(f"  Mongolian   : Whisper {WHISPER_MODEL} (TinyASR for English/auto-detect)", flush=True)
    print(f"  language    : {LANG}" + (f" (candidates: {', '.join(langs) or 'none'})" if LANG == "auto" else ""), flush=True)
    if diar_ok:
        print("  speakers    : sherpa-onnx diarization ready", flush=True)
    elif not sherpa_ok:
        print("  speakers    : OFF - sherpa-onnx not installed (pip install sherpa-onnx numpy)", flush=True)
    else:
        print("  speakers    : OFF - models/diarization/*.onnx missing", flush=True)
    print(f"  demo clip   : {'demo/gaming-clip-demo.mp4' if DEMO.is_file() else 'not found'}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)

    with server, workspace(WORK_ROOT) as WORK:
        worker = threading.Thread(target=worker_loop, name="worker", daemon=True)
        worker.start()
        threading.Thread(target=janitor, name="expiry", daemon=True).start()
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        if not args.no_browser:
            threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.", flush=True)
        finally:
            STOP.set()
            worker.join(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
