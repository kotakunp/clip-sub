#!/usr/bin/env python3
"""Download the configured Whisper ASR model into the Hugging Face cache.

Used by `nixpacks.toml` at image build time so the deployed container starts with
the Mongolian model already cached (set HF_HOME=/opt/hf and CLIP_WHISPER_MODEL).
"""
from __future__ import annotations

import os

from huggingface_hub import snapshot_download


def main() -> None:
    models = [os.environ.get("CLIP_WHISPER_MODEL") or "Blgn94/whisper-large-v3-turbo-mn-lora"]
    for model in (os.environ.get("CLIP_WHISPER_MODELS") or "").split(","):
        model = model.strip()
        if model and model not in models:
            models.append(model)
    print(f"Fetching Whisper model(s) {', '.join(models)} (cache: {os.environ.get('HF_HOME', 'default')})", flush=True)
    for model in models:
        path = snapshot_download(model)
        print(f"Whisper model cached at {path}", flush=True)


if __name__ == "__main__":
    main()
