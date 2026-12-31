#!/usr/bin/env python3
"""Download the configured Whisper ASR model into the Hugging Face cache.

Used by `nixpacks.toml` at image build time so the deployed container starts with
the Mongolian model already cached (set HF_HOME=/opt/hf and CLIP_WHISPER_MODEL).
"""
from __future__ import annotations

import os

from huggingface_hub import snapshot_download


def main() -> None:
    model = os.environ.get("CLIP_WHISPER_MODEL") or "Blgn94/whisper-large-v3-turbo-mn-lora"
    print(f"Fetching Whisper model {model} (cache: {os.environ.get('HF_HOME', 'default')})", flush=True)
    path = snapshot_download(model)
    print(f"Whisper model cached at {path}", flush=True)


if __name__ == "__main__":
    main()
