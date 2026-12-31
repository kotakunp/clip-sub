"""Per-process scratch space. An OS lock is released even after a crash."""
import contextlib
import os
import re
import secrets
import shutil
from pathlib import Path


def lock(handle):
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


def reap(root: Path):
    for path in root.glob("run-*"):
        if not re.fullmatch(r"run-[a-f0-9]{32}", path.name) or path.is_symlink():
            continue
        marker = path / ".owner"
        if marker.is_symlink():
            continue
        try:
            with marker.open("r+b") as handle:
                lock(handle)
                if handle.read() != path.name.encode():
                    continue
            # Run names are never reused. An unlocked, initialized run is abandoned.
            shutil.rmtree(path)
        except OSError:
            continue


@contextlib.contextmanager
def workspace(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    reap(root)
    path = root / ("run-" + secrets.token_hex(16))
    path.mkdir(mode=0o700)
    try:
        with (path / ".owner").open("x+b") as handle:
            lock(handle)
            handle.write(path.name.encode())
            handle.flush()
            yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
