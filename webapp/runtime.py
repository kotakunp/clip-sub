"""Checks shared by setup and the HTTP server."""
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = json.loads((ROOT / "artifacts.json").read_text(encoding="utf-8"))
WINDOWS_X64 = os.name == "nt" and platform.machine().lower() in {"amd64", "x86_64"}
PREBUILT = ROOT / "bin/win-x64/tinyasr-mn.exe"
BUILT = ROOT / "target/release" / ("tinyasr-mn.exe" if os.name == "nt" else "tinyasr-mn")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024**2), b""):
            sha.update(block)
    return sha.hexdigest()


def verified(path, destination=None):
    name = (destination or path).relative_to(ROOT).as_posix()
    return path.is_file() and digest(path) == ARTIFACTS["sha256"][name]


def engine():
    if BUILT.is_file() or not WINDOWS_X64:
        return BUILT
    return PREBUILT if verified(PREBUILT) else BUILT


def runnable(path, version="-version"):
    try:
        proc = subprocess.run([str(path), version], capture_output=True, timeout=10,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def engine_ready(path):
    if not path.is_file() or not runnable(path, "--version"):
        return False
    try:
        return b"--pcm-f32" in subprocess.check_output([str(path), "--help"], timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
