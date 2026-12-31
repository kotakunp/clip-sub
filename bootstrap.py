#!/usr/bin/env python3
"""One-command setup for clip-sub (Squad Transcript + tinyasr-mn CLI).

Makes a fresh clone ready to run on another machine. Safe to re-run: every step only fixes what is missing.

  1. Python packages : sherpa-onnx + numpy (installed with pip when missing)
  2. Model files     : verifies models/ (all shipped in the repo); re-downloads any that are missing
  3. Recognizer      : target/release/tinyasr-mn(.exe) — built with cargo when Rust is available,
                       otherwise the prebuilt Windows x64 binary (bin/win-x64/) is copied
  4. ffmpeg          : uses ffmpeg/ffprobe from PATH or tools/ffmpeg/; on Windows a static build is
                       downloaded automatically when neither is present

Usage:
    python bootstrap.py              # set everything up (only touches what is missing)
    python bootstrap.py --check      # report only; exit 1 if something is missing
    python bootstrap.py --skip-ffmpeg
    python bootstrap.py --skip-pip

On Windows you can also double-click setup.cmd (setup only) or start-webapp.cmd (setup + run the app).
"""
from __future__ import annotations

import argparse
import gzip
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from webapp import runtime

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
TINYASR_MODELS = ROOT / "tinyasr" / "models"
TOOLS_FFMPEG = ROOT / "tools" / "ffmpeg"
PREBUILT_WIN = ROOT / "bin" / "win-x64" / "tinyasr-mn.exe"
IS_WIN = os.name == "nt"
EXE_NAME = "tinyasr-mn.exe" if IS_WIN else "tinyasr-mn"
EXE = ROOT / "target" / "release" / EXE_NAME

HF = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/" + runtime.ARTIFACTS["tinyasr_models"] + "/models/"
GH = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
FFMPEG_WIN_ZIP = "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip"
FFMPEG_SHA = "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd"

# Every model the web app / CLI needs, with exact byte sizes used for verification.
MODEL_SPECS = [
    {"rel": "silero_vad.onnx", "size": 2_204_103, "local_gz": "silero_vad.onnx.gz"},
    {"rel": "tinypar.tpar", "size": 809_036, "local_gz": "tinypar.tpar.gz"},
    {"rel": "tinylid.bin", "size": 4_443_098, "local_gz": "tinylid.bin.gz"},
    {"rel": "mn.tzf", "size": 41_184_009, "url_gz": HF + "mn.tzf.gz"},
    {"rel": "en.tzf", "size": 36_923_569, "url_gz": HF + "en-es-it-pt.tzf.gz"},
    {"rel": "diarization/3dspeaker_eres2net_base.onnx", "size": 39_593_762,
     "url": GH + "speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"},
    {"rel": "diarization/sherpa-onnx-pyannote-segmentation-3-0/model.onnx", "size": 5_992_913,
     "url_tar": GH + "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
     "tar_suffix": "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"},
]


def mb(n: float) -> str:
    return f"{n / 1e6:.1f} MB"


def _clear_line() -> None:
    sys.stdout.write("\r" + " " * 70 + "\r")
    sys.stdout.flush()


# ---------------------------------------------------------------------------------------------------------------
# Download / unpack helpers
# ---------------------------------------------------------------------------------------------------------------

def download(url: str, dest: Path, expected_size: int | None = None) -> None:
    """Download url to dest (via a .part file) with a progress line; retries once on failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    tty = sys.stdout.isatty()
    last_err: Exception | None = None
    for attempt in (1, 2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "clip-sub-bootstrap/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length") or 0) or (expected_size or 0)
                done = 0
                t0 = time.time()
                last_print = 0.0
                with open(part, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 16)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if tty:
                            now = time.time()
                            if now - last_print > 0.25:
                                last_print = now
                                if total:
                                    sys.stdout.write(f"\r          {100.0 * done / total:5.1f}%  {mb(done)} / {mb(total)}")
                                else:
                                    sys.stdout.write(f"\r          {mb(done)}")
                                sys.stdout.flush()
                if tty:
                    _clear_line()
            size = part.stat().st_size
            if expected_size is not None and size != expected_size:
                raise IOError(f"size mismatch: got {size} bytes, expected {expected_size}")
            if expected_size is not None and not runtime.verified(part, dest):
                raise IOError(f"SHA-256 mismatch: {dest.name}")
            part.replace(dest)
            if not tty:
                print(f"          downloaded {mb(size)} in {time.time() - t0:.0f}s")
            return
        except Exception as e:  # noqa: BLE001 - retry once, then report
            last_err = e
            if tty:
                _clear_line()
            part.unlink(missing_ok=True)
            if attempt == 1:
                time.sleep(1.0)
    raise RuntimeError(f"download failed: {last_err}")


def gunzip_to(src: Path, dst: Path, expected_size: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    try:
        with gzip.open(src, "rb") as fi, open(part, "wb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 20)
        size = part.stat().st_size
        if size != expected_size:
            raise IOError(f"size mismatch after unpacking: got {size} bytes, expected {expected_size}")
        if not runtime.verified(part, dst):
            raise IOError(f"SHA-256 mismatch: {dst.name}")
        part.replace(dst)
    finally:
        part.unlink(missing_ok=True)


def extract_tar_member(url: str, suffix: str, dest: Path, expected_size: int) -> None:
    tmp = MODELS / (".dl-" + dest.name + ".tar.bz2")
    part = dest.with_name(dest.name + ".part")
    try:
        print(f"  fetching  {dest.relative_to(MODELS).as_posix()} ({mb(expected_size)} unpacked, {url.rsplit('/', 1)[-1]})")
        download(url, tmp)
        with tarfile.open(tmp, "r:bz2") as tf:
            member = None
            for m in tf.getmembers():
                if m.isfile() and m.name.replace("\\", "/").endswith(suffix):
                    member = m
                    break
            if member is None:
                raise RuntimeError(f"{suffix} not found inside the archive")
            f = tf.extractfile(member)
            if f is None:
                raise RuntimeError("cannot read the archive member")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(part, "wb") as out:
                shutil.copyfileobj(f, out, 1 << 20)
        size = part.stat().st_size
        if size != expected_size:
            raise IOError(f"size mismatch after unpacking: got {size} bytes, expected {expected_size}")
        if not runtime.verified(part, dest):
            raise IOError(f"SHA-256 mismatch: {dest.name}")
        part.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
        part.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------------------------------------------

def _deps_report() -> tuple[bool, str]:
    code = "import numpy, sherpa_onnx; print(numpy.__version__ + ' ' + sherpa_onnx.__version__)"
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    except Exception as e:  # noqa: BLE001
        return False, str(e)
    return (p.returncode == 0, (p.stdout or "").strip())


def _print_deps_ok(out: str) -> None:
    parts = out.split(" ", 1)
    nv, sv = parts[0], (parts[1] if len(parts) > 1 else "")
    print(f"  ok        numpy {nv}, sherpa-onnx {sv}")


def ensure_python(check_only: bool, skip_pip: bool) -> list[str]:
    print("== [1/4] Python packages (sherpa-onnx, numpy)")
    ok, out = _deps_report()
    if ok:
        _print_deps_ok(out)
        return []
    hint = f'"{sys.executable}" -m pip install sherpa-onnx numpy'
    if check_only:
        print("  MISSING   sherpa-onnx / numpy")
        return [f"Python packages missing: run {hint}"]
    if skip_pip:
        print("  MISSING   sherpa-onnx / numpy (skipped: --skip-pip)")
        return [f"Python packages missing: run {hint}"]
    print("  installing sherpa-onnx and numpy with pip ...")
    try:
        rc = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-r", str(ROOT / "requirements.txt")]).returncode
    except Exception as e:  # noqa: BLE001
        rc = -1
        print(f"  pip could not run: {e}")
    ok, out = _deps_report()
    if ok:
        _print_deps_ok(out)
        return []
    print("  FAILED    pip could not install the packages")
    return [f"pip install failed (exit {rc}); run it yourself: {hint}"]


def ensure_models(check_only: bool) -> list[str]:
    total = sum(s["size"] for s in MODEL_SPECS)
    print(f"== [2/4] Model files in models/ ({len(MODEL_SPECS)} files, {mb(total)})")
    problems: list[str] = []
    for spec in MODEL_SPECS:
        rel: str = spec["rel"]
        size: int = spec["size"]
        dest = MODELS / rel
        if dest.is_file() and dest.stat().st_size == size and runtime.verified(dest):
            print(f"  ok        {rel}")
            continue
        if check_only:
            state = "INVALID" if dest.is_file() else "MISSING"
            print(f"  {state:<9} {rel}")
            problems.append(f"models/{rel} is {state.lower()}")
            continue
        try:
            if "local_gz" in spec:
                src = TINYASR_MODELS / spec["local_gz"]
                if not src.is_file():
                    raise RuntimeError(f"bundled tinyasr/models/{spec['local_gz']} is missing")
                print(f"  unpack    {rel} (from tinyasr/models/{spec['local_gz']})")
                gunzip_to(src, dest, size)
            elif "url_gz" in spec:
                print(f"  fetching  {rel} ({mb(size)}) from Hugging Face ...")
                tmp = MODELS / ("." + dest.name + ".download.gz")
                try:
                    download(spec["url_gz"], tmp)
                    gunzip_to(tmp, dest, size)
                finally:
                    tmp.unlink(missing_ok=True)
            elif "url" in spec:
                print(f"  fetching  {rel} ({mb(size)}) ...")
                download(spec["url"], dest, expected_size=size)
            elif "url_tar" in spec:
                extract_tar_member(spec["url_tar"], spec["tar_suffix"], dest, size)
            print(f"  ok        {rel}")
        except Exception as e:  # noqa: BLE001
            print(f"  FAILED    {rel}: {e}")
            problems.append(f"could not fetch models/{rel}: {e}")
    return problems


def _exe_stale() -> bool:
    if not EXE.is_file():
        return True
    t = EXE.stat().st_mtime
    watched = [*(ROOT / "src").rglob("*.rs"), ROOT / "Cargo.toml", ROOT / "Cargo.lock", ROOT / "tinyasr" / "Cargo.toml"]
    src_dir = ROOT / "tinyasr" / "src"
    if src_dir.is_dir():
        watched += list(src_dir.rglob("*.rs"))
    return any(p.is_file() and p.stat().st_mtime > t for p in watched)


def _install_prebuilt(reason: str) -> bool:
    if not runtime.WINDOWS_X64 or not runtime.verified(PREBUILT_WIN):
        return False
    EXE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PREBUILT_WIN, EXE)
    if not runtime.engine_ready(EXE):
        return False
    print(f"  ok        {reason}: copied prebuilt bin/win-x64/tinyasr-mn.exe -> target/release/tinyasr-mn.exe")
    return True


def ensure_binary(check_only: bool) -> list[str]:
    print("== [3/4] Recognizer binary (target/release/tinyasr-mn)")
    if EXE.is_file() and not _exe_stale() and runtime.engine_ready(EXE):
        print(f"  ok        target/release/{EXE_NAME} is up to date")
        return []
    state = "MISSING" if not EXE.is_file() else "OUTDATED"
    hint = "run 'cargo build --release' (or re-run bootstrap)"
    if check_only:
        print(f"  {state:<9} target/release/{EXE_NAME}")
        return [f"recognizer binary is {state.lower()}: {hint}"]
    cargo = shutil.which("cargo")
    if cargo:
        print("  building  cargo build --release (the first build takes 1-3 minutes) ...")
        try:
            rc = subprocess.run([cargo, "build", "--release", "--locked"], cwd=str(ROOT)).returncode
        except Exception as e:  # noqa: BLE001
            rc = -1
            print(f"  cargo could not run: {e}")
        if rc == 0 and runtime.engine_ready(EXE):
            print(f"  ok        built target/release/{EXE_NAME}")
            return []
        print(f"  FAILED    cargo build --release exited with {rc}")
        if IS_WIN and _install_prebuilt("build failed"):
            return []
    if IS_WIN and _install_prebuilt("Rust/cargo not available"):
        return []
    print("  FAILED    no Rust toolchain and no prebuilt binary for this platform")
    return ["cannot build the recognizer: install Rust from https://rustup.rs and re-run "
            "(on Windows x64 a prebuilt binary is used automatically when Rust is absent)"]


def _ffmpeg_found() -> tuple[str, str] | None:
    sys_ff, sys_fp = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if sys_ff and sys_fp and all(runtime.runnable(x) for x in (sys_ff, sys_fp)):
        return sys_ff, sys_fp
    if IS_WIN:
        b_ff, b_fp = TOOLS_FFMPEG / "ffmpeg.exe", TOOLS_FFMPEG / "ffprobe.exe"
        if b_ff.is_file() and b_fp.is_file() and all(runtime.runnable(x) for x in (b_ff, b_fp)):
            return str(b_ff), str(b_fp)
    return None


def ensure_ffmpeg(check_only: bool, skip: bool) -> list[str]:
    print("== [4/4] ffmpeg + ffprobe")
    found = _ffmpeg_found()
    if found:
        ff, _ = found
        note = " (bundled in tools/ffmpeg)" if Path(ff).resolve().is_relative_to(TOOLS_FFMPEG.resolve()) else ""
        print(f"  ok        {ff}{note}")
        return []
    hint = "install ffmpeg (e.g. 'brew install ffmpeg' or 'sudo apt install ffmpeg') and re-run" if not IS_WIN \
        else "install ffmpeg ('winget install Gyan.FFmpeg') or re-run bootstrap to download a build"
    if skip:
        print("  skipped   ffmpeg / ffprobe not found (--skip-ffmpeg)")
        return []
    if check_only:
        print("  MISSING   ffmpeg / ffprobe")
        return [f"ffmpeg and ffprobe are not available: {hint}"]
    if not IS_WIN:
        print("  FAILED    ffmpeg / ffprobe not found")
        return [f"ffmpeg and ffprobe are not available: {hint}"]
    print("  downloading ffmpeg static build for Windows (~114 MB) ...")
    tmp_zip = MODELS / ".ffmpeg-win.zip"
    try:
        TOOLS_FFMPEG.mkdir(parents=True, exist_ok=True)
        MODELS.mkdir(exist_ok=True)
        download(FFMPEG_WIN_ZIP, tmp_zip)
        got: set[str] = set()
        if runtime.digest(tmp_zip) != FFMPEG_SHA:
            raise IOError("FFmpeg archive SHA-256 mismatch")
        with zipfile.ZipFile(tmp_zip) as zf:
            for info in zf.infolist():
                name = info.filename.replace("\\", "/")
                low = name.lower()
                if "/bin/" not in low:
                    continue
                base = low.rsplit("/", 1)[-1]
                if base in ("ffmpeg.exe", "ffprobe.exe"):
                    out = TOOLS_FFMPEG / base
                    with zf.open(info) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)
                    got.add(base)
        if got != {"ffmpeg.exe", "ffprobe.exe"}:
            raise RuntimeError(f"unexpected archive contents (found: {sorted(got) or 'nothing'})")
        p = subprocess.run([str(TOOLS_FFMPEG / "ffmpeg.exe"), "-version"], capture_output=True, timeout=60)
        if p.returncode != 0 or not runtime.runnable(TOOLS_FFMPEG / "ffprobe.exe"):
            raise RuntimeError("the extracted FFmpeg tools do not run")
        print("  ok        installed tools/ffmpeg/ffmpeg.exe + ffprobe.exe")
        return []
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED    {e}")
        return [f"could not install ffmpeg automatically ({e}): {hint}"]
    finally:
        tmp_zip.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------

def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    ap = argparse.ArgumentParser(
        description="One-command setup for clip-sub: Python packages, models, recognizer binary and ffmpeg.")
    ap.add_argument("--check", action="store_true", help="report what is missing without changing anything (exit 1 if incomplete)")
    ap.add_argument("--skip-ffmpeg", action="store_true", help="don't check or install ffmpeg")
    ap.add_argument("--skip-pip", action="store_true", help="don't install Python packages")
    args = ap.parse_args()

    if sys.version_info < (3, 10):
        print(f"Python 3.10+ is required (this is Python {sys.version.split()[0]}).")
        return 1

    print("clip-sub setup" + (" (check only)" if args.check else "")
          + f" — Python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    problems: list[str] = []
    problems += ensure_python(args.check, args.skip_pip)
    problems += ensure_models(args.check)
    problems += ensure_binary(args.check)
    problems += ensure_ffmpeg(args.check, args.skip_ffmpeg)
    print()

    if problems:
        print(f"{'Missing' if args.check else 'Setup incomplete'}: {len(problems)} item(s)")
        for p in problems:
            print("  - " + p)
        return 1

    print("Everything is ready.")
    if args.check:
        return 0
    if IS_WIN:
        print("Start the app :  start-webapp.cmd        (or: python webapp\\server.py)")
    else:
        print("Start the app :  python webapp/server.py")
    print(f"Lyrics CLI    :  target/release/{EXE_NAME} --help")
    return 0


if __name__ == "__main__":
    sys.exit(main())
