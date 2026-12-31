# Deploying Clip-sub with Dokploy

For a private instance, choose **Nixpacks** at the repository root. [nixpacks.toml](nixpacks.toml) selects the Python provider, installs FFmpeg and Python in a Debian Rust image, builds the locked CLI, checks the runtime before serving and runs the server as the unprivileged user `clip`. See the [Nixpacks configuration reference](https://nixpacks.com/docs/configuration/file).

1. Set a strong random **runtime-only** `CLIP_PASSWORD` in the hosting environment. Keep it out of build arguments, source files and logs. Non-loopback startup requires this variable. Sign in with username `clip` and the configured password.
2. Route HTTPS to container port **3000**. Set `PORT` to override it. Keep the container port private. Preserve Host and Authorization headers and use a proxy request size limit that matches your chosen upload budget. Send a Content-Length on uploads.
3. Configure **one replica**. The worker queue, job IDs and speaker model cache live in one process. Start with four CPU cores, 4 GiB RAM and enough temporary disk for the configured budget plus build space. Measure on representative media before raising the limits.
4. Use `GET /healthz` for an unauthenticated readiness probe. It returns 200 when the transcription engine, models, NumPy and media tools are usable, otherwise 503. The authenticated `GET /api/health` includes speaker detection status. Allow for initial model checks.
5. After deployment, sign in and try the demo. Confirm a speaker-colored result, seek, edit a word, export JSON, then delete the clip. A redeploy interrupts active jobs and invalidates their URLs.

## Storage and resource settings

The hosted service receives uploaded audio and video. Use it only with trusted people who share a password. It has no per-user accounts. Put access controls, request throttling and TLS termination at the reverse proxy. This configuration is for a private team, not anonymous uploads.

| Environment variable | Nixpacks default | Meaning |
| --- | ---: | --- |
| CLIP_WORK_ROOT | /tmp/clip-sub | Writable temporary directory, no persistent volume required |
| CLIP_MAX_UPLOAD_MB | 512 | Maximum input size in MiB |
| CLIP_MAX_SECONDS | 1800 | Maximum decoded duration |
| CLIP_PREVIEW_MB | 512 | Maximum generated browser preview in MiB |
| CLIP_DISK_MB | 4096 | Per-process working budget in MiB |
| CLIP_MAX_JOBS | 4 | Concurrent reservations, queued, processing and track selection jobs |
| CLIP_RETENTION_SECONDS | 1800 | Inactivity period for results, errors and track selection |
| CLIP_THREADS | 4 | CPU threads for recognition and speaker detection |
| CLIP_ASR_BACKEND | whisper | `tinyasr` (tiny/fast, all languages) or `whisper` (Mongolian uses a larger Whisper fine-tune; English and language auto-detection still use TinyASR) |
| CLIP_WHISPER_MODEL | Blgn94/whisper-large-v3-turbo-mn-lora | Default Hugging Face model ID or local path for the Whisper backend. `BuzzASR/mongolian` (large-v3, ~3 GB, slower on CPU) is more accurate. The build prefetches it into `HF_HOME=/opt/hf`; changing the model later downloads it on first use |
| CLIP_WHISPER_MODELS | (empty) | Comma-separated extra Whisper models offered in the web app model dropdown and prefetched at build time (e.g. `BuzzASR/mongolian`). The default `CLIP_WHISPER_MODEL` is always included |
| HF_HOME | /opt/hf | Hugging Face cache directory shared by the image build and the runtime |

The Whisper backend needs `requirements-whisper.txt` (CPU-only PyTorch + Transformers, ~200 MB on disk plus the model). Run `pip install -r requirements-whisper.txt` locally, or use the Docker image which installs it and prefetches the configured model. `GET /api/health` reports `asr`, `whisper` and `whisper_model`; readiness fails if the Whisper backend is selected but the packages are missing.

At most 256 jobs, including retained results, can coexist. The budget reserves room for a preview, PCM and 64 MiB of overhead for one worker. A full queue or budget returns 429. Active downloads defer deletion until the reader finishes. Replacing or deleting a clip discards its server files. Edits exist in the browser until exported. Startup reclaims abandoned run directories marked by this application. If upgrading from the original release, review and remove old unmarked upload directories manually after stopping old instances.

## Local container check

With Docker and Nixpacks available, run the following from the repository root. Use an exported `CLIP_PASSWORD` generated for the test.

```sh
nixpacks plan .
nixpacks build . --name clip-sub:local
docker run --rm -p 127.0.0.1:3000:3000 -e CLIP_PASSWORD clip-sub:local
```

Open http://127.0.0.1:3000/ and check http://127.0.0.1:3000/healthz. The [local development instructions](README.md) still default to loopback, with no password required.
