# tinyasr-mn — local speech tools (Mongolian + English)

Both tools run on CPU. By default your files stay on the local machine. For a private hosted instance, follow the [Dokploy / Nixpacks guide](DEPLOY.md). Hosted uploads are processed on the server.

1. **Squad Transcript** — a drag-and-drop local web page for gaming clips: transcribes what is being said,
   detects who is speaking in a voice-chat mix and colors every speaker, with a click-to-seek player and
   HTML / SRT / VTT / TXT / JSON export. → [Gaming clip transcriber (web app)](#gaming-clip-transcriber-web-app)
2. **`tinyasr-mn` CLI** — transcribes any audio/video with TinyASR and writes timed lyrics (LRC, enhanced LRC,
   ASS karaoke, SRT, JSON, TXT). Built for Mongolian karaoke; also handles English and `--lang auto`.
   → [Karaoke / timed lyrics (CLI)](#karaoke--timed-lyrics-cli)

Both use [TinyASR](https://github.com/dkaraush/tinyasr) (~35 MB INT4 models, word-level timestamps, built-in Silero
VAD, optional `tinypar` line-break model) and ffmpeg for decoding.

---

## Quick start on any machine

The repo ships the models (`models/`, ~131 MB) and a prebuilt Windows x64 recognizer
(`bin/win-x64/tinyasr-mn.exe`), so on Windows x64 you can start with **Python 3.10+**. Linux and macOS also need Rust 1.88+ and FFmpeg with ffprobe.

```powershell
git clone https://github.com/kotakunp/clip-sub.git
cd clip-sub
python bootstrap.py          # or double-click setup.cmd
python webapp\server.py      # opens http://127.0.0.1:8765/  (Windows: double-click start-webapp.cmd)
```

`bootstrap.py` is idempotent — it checks four things and only fixes what is missing:

| Step | What it does |
|---|---|
| Python packages | `pip install -r requirements.txt` (speaker detection) if they cannot be imported |
| Model files | verifies all 7 files in `models/` by size and SHA-256; downloads/unpacks any that are missing |
| Recognizer binary | builds `target/release/tinyasr-mn` with `cargo build --release` if Rust is installed; otherwise (Windows) copies the prebuilt `bin/win-x64/tinyasr-mn.exe` |
| ffmpeg / ffprobe | uses `PATH`; if absent on Windows, downloads a static ffmpeg build into `tools/ffmpeg/` (the server and CLI both look there automatically) |

Useful flags: `python bootstrap.py --check` (report only, exit code 1 if something is missing),
`--skip-pip`, `--skip-ffmpeg`. On Windows, `start-webapp.cmd` runs the setup automatically before starting the server.
On Linux/macOS install Rust (https://rustup.rs; use the stable toolchain) and ffmpeg
(`brew install ffmpeg` / `sudo apt install ffmpeg`), then run the same `python bootstrap.py`.

---

## Gaming clip transcriber (web app)

Drop a clip on the page → see who said what, in color.

### Setup

Run `python bootstrap.py` (see [Quick start on any machine](#quick-start-on-any-machine)); `setup.cmd` and
`start-webapp.cmd` do the same on Windows. Everything is also available by hand:

```powershell
python -m pip install -r requirements.txt                # speaker detection (sherpa-onnx brings numpy)
# optional: larger Mongolian Whisper backend (CLIP_ASR_BACKEND=whisper)
python -m pip install -r requirements-whisper.txt
cargo build --release                                   # or copy bin\win-x64\tinyasr-mn.exe to target\release\
# models/ is already in the repo; bootstrap.py re-downloads anything that is missing
```

### Run

```powershell
python webapp\server.py
# or double-click start-webapp.cmd (runs setup first, then starts the server)
```

It starts a local server on `http://127.0.0.1:8765/` and opens the page in your browser. Press `Ctrl+C` to stop.

| Option | Default | Meaning |
|---|---|---|
| `--port <n>` | `8765` | Port for the local server (defaults to `127.0.0.1`) |
| `--no-browser` | off | Don't open the browser automatically |
| `--lang <code>` | `auto` | `auto` detects English/Mongolian per clip with `tinylid`; or force `en` / `mn` |
| `--threshold <f>` | `0.6` | Diarization clustering threshold: higher = fewer speakers, lower = more (try 0.55–0.7) |
| `--gap <s>` | `0.8` | Pause that starts a new line for the same speaker |
| `--threads <n>` | min(cores, 8) | CPU threads for speaker detection |

### Use it

1. **Drop a clip** (mp4, mkv, webm, mov, mp3, wav, flac, m4a, ogg…) anywhere on the page, click **browse files**, or
   press **▶ Try the demo clip** (a synthetic 3-voice gaming chat, `demo/gaming-clip-demo.mp4`).
2. Watch the stages: *Uploading → Decoding audio → (Preparing browser preview) → Transcribing → Detecting speakers*.
   A 40 s clip takes about 2.5–3.5 s on this machine (TinyASR ~0.3 s + sherpa-onnx diarization ~2.3 s).
3. **Read the colored transcript**: each speaker gets a color and a "Speaker N" label.
   - **Click a line or a word** to jump the video there. While playing, the current line is highlighted, the
     spoken word is lit up, and the transcript auto-scrolls ("Follow playback").
   - **Click a speaker name** to rename them (e.g. "Ghost", "Azaa") — names are used in every export.
   - **Click a speaker chip** in the legend to dim that speaker's lines (to read one person's part).
   - **Export**: standalone colored `HTML`, `SRT`, `VTT` (`<v Speaker>` voice tags, colors follow the timestamps in
     players that support them), `TXT`, `JSON` (turns, speakers, word timings), or **Copy text**.
4. Choose **Edit** on a turn to correct words, reassign a speaker, split or merge. All exports reflect the edits. Export before deleting or replacing your clip.
5. **Cancel clip** stops pending work. **Delete & start over** removes the clip. Local results expire after an hour of inactivity by default. Each server gets its own temporary directory.

### How it works

1. The page uploads the raw file (`POST /api/clips`) and polls `GET /api/clips/<id>` every 300 ms; jobs run one at a
   time on a worker thread (a second clip shows *Queued…* until the first finishes).
2. The browser offers a choice for multi-track captures. FFmpeg decodes the selected stream once to 16 kHz mono PCM, retaining leading silence. Incompatible containers and multi-track sources get a browser preview with the selected audio.
3. The CLI reads that PCM with `--pcm-f32`. Choose auto detection or set the language before uploading. Comma-separated names and phrases become hotwords.

4. `sherpa-onnx` offline diarization runs on the PCM: pyannote segmentation 3.0 + 3D-Speaker ERes2Net embeddings +
   fast clustering → `(start, end, speaker)` segments.
5. Every recognized word is assigned to the speaker whose segment overlaps it most (nearby segments break gaps, distant or ambiguous gaps remain unknown). Words are grouped into turns: a new turn starts when the speaker changes
   or when the pause reaches `--gap` seconds. Speakers are numbered in order of first appearance; the page assigns
   colors and lets you rename/dim them.
6. `/media/<id>` streams the uploaded file with HTTP `Range` support so seeking works.

Send `X-Choose-Track: 1` to enable selection. If status is `select`, submit `POST /api/clips/<id>/track/<zero-based index>`. Otherwise audio defaults to the first track. Use `DELETE /api/clips/<id>` to cancel or delete.

API in short: `POST /api/clips` (raw body, `X-Filename: <url-encoded name>`) → `{"id"}`;
`POST /api/demo`; `GET /api/clips/<id>` → `{status: queued|running|select|done|error, stage, progress, result, error}`;
`GET /media/<id>`; `GET /api/health`. Result JSON: `{filename, lang, duration, turns:[{start,end,speaker,text,words}],
speakers:[{index,seconds,turns,words}], words, has_video, warnings}`.

### Measured accuracy (this machine)

| Clip | Result |
|---|---|
| Demo: 3 TTS voices, 40.9 s, hiss noise (`demo/gaming-clip-demo.mp4`) | lang `en` (p=0.73), 80 words, 13 lines, **3 speakers**; every line attributed to the right voice; 2.6 s |
| 42 s Mongolian vocal excerpt (`testsrc` video + vocal stem) | lang `mn` auto-detected, 30 words, 5 lines, 2.7 s |
| Same demo as `.mkv` | browser preview transcoded to H.264/AAC mp4, identical transcript, 3.3 s |
| Full vocal stem `.mp3` (175 s) | 63 words, 14 lines, audio-only player; queued behind it, the 40 s demo still finished within ~11 s total |
| Instrumental-only clip | friendly error: *"No speech could be detected in this clip…"* (no crash, no garbage) |

### Limitations (read before trusting labels)

- **Speaker detection is tuned for speech / voice chat**, not singing. On a solo song it will over-split one singer
  into several "speakers" (observed: 2–5 on a single vocal stem) — ignore labels for music.
- It does not know real names or account identities; it only groups voices by similarity. If two players sound alike,
  or people talk over each other, labels can swap inside a sentence. Try `--threshold 0.55` (more speakers) or `0.7`
  (fewer).
- Language is detected **once per clip** from the first ~30 s of speech. Mixed English+Mongolian clips use the
  dominant language for the whole clip; if a clip is mostly one language but has lines in the other, run it again
  with `--lang <code>` (or split the clip).
- TinyASR hears what is said, with the usual ASR mistakes on names, slang, crosstalk and loud game audio. Very quiet
  or heavily compressed Discord audio may lose lines.
- Shapes: the demo clip is generated with Windows TTS voices (not real players); real CS:GO/Valorant/etc. voice chat
  will have more crosstalk and peaking.
- Export before closing the page. Names and corrections live only in the browser.

---

## Karaoke / timed lyrics (CLI)

Turn a Mongolian (or English) song / recording into timed lyrics using TinyASR's ~35 MB INT4 models. Everything runs
locally on CPU: no GPU, no cloud, no Python (the web app above is the only Python part of the project).

The tool decodes any audio/video with `ffmpeg`, transcribes it with TinyASR (word-level timestamps, punctuation,
built-in Silero VAD, optional `tinypar` line-break model) and writes lyric files:

| Format | File | What it is | Use it with |
|---|---|---|---|
| `lrc` (default) | `<stem>.lrc` | Classic line-timed lyrics `[mm:ss.xx]text` | Almost any music player |
| `elrc` | `<stem>.karaoke.lrc` | Enhanced LRC with `<mm:ss.xx>` before every word | Karaoke-style LRC players that highlight words |
| `ass` | `<stem>.ass` | ASS karaoke subtitles with `{\kf…}` word sweeps | VLC, mpv, PotPlayer, Aegisub |
| `srt` | `<stem>.srt` | Subtitle cues, one per lyric line | Video players / editors |
| `json` | `<stem>.json` | Line + word timings for further processing | Your own scripts |
| `txt` | `<stem>.txt` | Plain text | Anything |

Sample outputs (from a vocal stem) are in [`examples/`](examples).

### Quick start

Requirements: Python 3.10+ and the models (shipped in `models/`). Run `python bootstrap.py` once after cloning: it
provides the binary at `target/release/tinyasr-mn.exe` (built with cargo, or copied from the prebuilt
`bin/win-x64/tinyasr-mn.exe` on Windows when Rust is absent) and finds `ffmpeg` on `PATH` or in `tools/ffmpeg/`.

```powershell
# Simplest: writes "song (vocals).lrc" next to the input
.\target\release\tinyasr-mn.exe "song (vocals).mp3"

# Full karaoke set into a folder
.\target\release\tinyasr-mn.exe "song (vocals).mp3" -f lrc,elrc,ass --out-dir lyrics

# Subtitles for a video, shifted by half a second
.\target\release\tinyasr-mn.exe live.mp4 -f srt --offset 0.5

# Enhanced LRC with metadata and known names/words as context hints
.\target\release\tinyasr-mn.exe vocals.flac -f elrc --title "Дууны нэр" --artist "Дууч" `
    --hotword "Улаанбаатар"

# Detect English vs Mongolian automatically, then transcribe
.\target\release\tinyasr-mn.exe clip.mp4 --lang auto -f srt
```

Run `tinyasr-mn --help` for the full option list. Language options: `--lang <code>` (default `mn`), `--lang auto`
(pick among the `<code>.tzf` models present in the model dir, or `--langs en,mn`), `--tinylid <path>`.

Existing exports require `--force` to replace. The source media is always protected. Choose either hotwords or free-text context per run. Use `--audio-track 1` for the second audio stream.

### Tips for good karaoke lyrics

- **Feed the vocal stem — especially for songs.** A normal mix (instrumental + vocal) runs without error, but the
  built-in VAD often treats singing over loud instruments as non-speech and skips those sections, so you get partial
  or no lyrics (measured on a 170 s mix: 38 words vs 69 words from its vocal stem; a 26 s full-mix excerpt that was
  transcribed fine from the stem returned "no speech was recognized"). A vocal stem (e.g. UVR / Mel-RoFormer /
  BS-RoFormer output) gives fuller text and cleaner timings. Instrumental-only audio produces nothing — expected.
- **Bias it with what you know.** `--context "song title, artist, a known lyric line"` or `--hotwords words.txt`
  (one phrase per line) helps with proper nouns and unusual words. `--hotword` can be repeated.
- **Fix timing drift** with `--offset <seconds>` (positive or negative), e.g. if the audio has a late intro or the
  lyrics should be shifted for a video.
- **Line shape:** by default the `tinypar` model decides line breaks (plus a 1.5 s pause rule and a 42-character
  limit). Tune with `--max-line <chars>` and `--gap <seconds>`, or use `--no-para` to build lines from sentences and
  pauses only.

### Testing accuracy (WER / CER)

1. Transcribe a vocal stem, e.g. into `lyrics\`:

   ```powershell
   .\target\release\tinyasr-mn.exe "song (vocals).mp3" -f txt,lrc --out-dir lyrics
   ```

2. Save the official lyrics as UTF-8 text in `reference.txt` (one line per lyric line, or one paragraph).
   Punctuation, capitalization and line breaks are ignored by the scorer.

3. Compare the transcript to the reference:

   ```powershell
   python tools\score.py reference.txt "lyrics\song (vocals).txt"
   ```

   The scorer accepts `.txt`, `.lrc`, `.karaoke.lrc`, `.srt` or `.json` as the hypothesis and prints:

   ```
   reference : 63 words, 358 chars  (reference.txt)
   hypothesis: 63 words, 357 chars  (lyrics\song (vocals).txt)

   WER:   4.76%   (3/63 edits: S=1 D=1 I=1)
   CER:   3.07%   (11/358 edits, spaces excluded)

   word edits (ref -> hypothesis):
     sub  'наран' -> 'нарны'
     del  'модны' (missing from transcript)
     ins  'тест' (extra in transcript)
   ```

   `S` = substituted, `D` = deleted (word missing from the transcript), `I` = inserted (extra word in the
   transcript). For reference, upstream TinyASR reports **11.9% WER / 4.5% CER** for Mongolian on FLEURS
   (read speech); singing over music is harder, so expect higher numbers on vocal stems and lower ones on clean
   spoken recordings.

A ready-made set of outputs to eyeball is in [`examples/`](examples) (`banzan-gitar.lrc`, `.karaoke.lrc`, `.ass`,
`.srt`, `.json`) — transcribed from the vocal stem of a Mongolian song.

### Building

```powershell
cargo build --release
# -> target\release\tinyasr-mn.exe
```

Or, without Rust on Windows x64, use the prebuilt `bin\win-x64\tinyasr-mn.exe` (`bootstrap.py` copies it there, and
`webapp/server.py` falls back to it when `target/release` is empty). The recognizer uses the vendored
`tinyasr` crate in `tinyasr/` (sparse clone of upstream, Apache-2.0). `tinyasr` compiles with plain `cargo` on
MSVC/GNU/Linux/macOS — and the CLI uses locked versions of same-file and tempfile for safe output.

### Models

All models are **committed in this repo** (`models/`, 131 MB total), so a clone is ready to use. `bootstrap.py`
verifies every file by size and SHA-256 and re-downloads/unpacks any that are missing.
`models/` is looked up relative to the current directory, next to the executable (or up to 3 parent folders), or via
`--model-dir` / the `TINYASR_MODEL_DIR` environment variable.

| File | Size | Source |
|---|---|---|
| `models/mn.tzf` | 41.2 MB | gunzip of `mn.tzf.gz` from Hugging Face `TelegramMessenger/TinyASR` (Mongolian recognizer) |
| `models/en.tzf` | 36.9 MB | gunzip of `en-es-it-pt.tzf.gz` from Hugging Face (multilingual pack, used with `--lang en`) |
| `models/tinylid.bin` | 4.4 MB | gunzip of `tinyasr/models/tinylid.bin.gz` (spoken-language ID for `--lang auto`) |
| `models/silero_vad.onnx` | 2.2 MB | gunzip of `tinyasr/models/silero_vad.onnx.gz` (voice activity detection) |
| `models/tinypar.tpar` | 0.8 MB | gunzip of `tinyasr/models/tinypar.tpar.gz` (optional line breaks) |
| `models/diarization/sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | 6.0 MB | `sherpa-onnx-pyannote-segmentation-3-0.tar.bz2` from the sherpa-onnx speaker-segmentation release |
| `models/diarization/3dspeaker_eres2net_base.onnx` | 39.6 MB | `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` from the sherpa-onnx speaker-recognition release (3D-Speaker ERes2Net) |

Run `python bootstrap.py` to restore missing or damaged models. The bundled compressed files cover VAD, language ID and paragraph breaks. Bootstrap retrieves the other models from the sources in the script. [artifacts.json](artifacts.json) records digests and source revisions. The Windows x64 executable was cross-built from the listed commit with Rust 1.96 and LLVM-MinGW 20261215 using the Windows GNU LLVM target and static libunwind.

Other languages: download the matching `.tzf.gz` from the [TinyASR model list](https://huggingface.co/TelegramMessenger/TinyASR),
gunzip it into `models/` and pass `--lang <code>` (or `--model <path>` when the pack covers several languages, e.g.
`en-es-it-pt.tzf` with `--lang es`).

### How the CLI works

1. `ffmpeg` (from `PATH`, or `tools/ffmpeg/ffmpeg.exe` when `bootstrap.py` downloaded it there) decodes the input to
   16 kHz mono float PCM (streamed from a pipe).
2. The PCM is pushed into TinyASR's `Transcription` in fixed 40 ms frames (640 samples), draining decoded pieces after
   each push. This cadence is deterministic run-to-run and preserves continuations of long sung passages that larger
   pushes were observed to drop.
3. TinyASR runs Silero VAD, cuts the audio at pauses / end-of-turn / 20 s, and decodes each piece with the full-context
   pass (`--beam`, default 4), yielding `Word { text, start, end, join }`.
4. With `tinypar` loaded, `\n` / `\n\n` marker words arrive in the stream; lines are split there, at large pauses
   (`--gap`), at sentence ends (when `tinypar` is off), and overlong lines are split at the best pause/punctuation
   boundary (`--max-line`).
5. Lines are rendered to the requested formats and written out.

The 40 ms feed, model loading, ffmpeg decoding and format rendering live in [`src/main.rs`](src/main.rs).

### Notes & limitations (CLI)

- TinyASR recognizes what it *hears*; it does not look up official lyrics. Singing, reverb and harmonies cause the
  usual ASR mistakes (word forms, names, verse repeats). Context biasing and a clean vocal stem help.
- Word timings come from the model's frame alignment (40 ms frames), so expect roughly ±0.1–0.3 s accuracy; line and
  word starts are the reliable part. ASS/SRT cue ends get a small hold (+0.35 s, never overlapping the next line).
- Instrumental / silence-only audio exits with a clear "no speech was recognized" error.
- TinyASR, including its models, is Apache-2.0; the models were trained primarily on YODAS v3 (CC BY 3.0), and VAD uses
  Silero VAD (MIT). See the upstream repository for details.

---

## Project layout

```
clip-sub/
├─ bootstrap.py          one-command setup: Python packages, models, recognizer binary, ffmpeg (idempotent)
├─ setup.cmd             Windows double-click wrapper for `python bootstrap.py`
├─ start-webapp.cmd      Windows launcher: runs bootstrap, then starts the web app
├─ src/main.rs           CLI: decoding, line building, LRC/ELRC/SRT/ASS/JSON/TXT renderers, --lang auto (tinylid)
├─ webapp/
│  ├─ server.py          local web app server: upload API, job queue, ffmpeg + TinyASR + sherpa-onnx pipeline
│  ├─ static/            index.html, style.css, app.js (the drag-and-drop page, no dependencies/build step)
│  └─ work/              temp uploads & previews (recreated at server start, gitignored)
├─ bin/win-x64/          prebuilt tinyasr-mn.exe for Windows x64 (used when Rust is not installed)
├─ demo/                 gaming-clip-demo.mp4 (synthetic 3-voice demo clip)
├─ models/               mn.tzf, en.tzf, tinylid.bin, silero_vad.onnx, tinypar.tpar, diarization/*.onnx (committed)
├─ examples/             sample CLI outputs (banzan-gitar.lrc / .karaoke.lrc / .ass / .srt / .json)
├─ tools/score.py        WER / CER scorer against reference lyrics (Python, stdlib only)
├─ tools/ffmpeg/         only if bootstrap.py downloaded ffmpeg here (gitignored)
├─ tinyasr/              vendored https://github.com/dkaraush/tinyasr (src, include, Cargo.toml, 3 model .gz)
└─ target/release/tinyasr-mn.exe   built by cargo, or copied from bin/ (gitignored)
```

## Validation

Build the release binary before running the Python integration suite. The CI workflow also tests the shipped Windows executable and builds the Docker image without publishing it.

```sh
cargo test --locked
cargo test --manifest-path tinyasr/Cargo.toml
cargo build --release --locked
python bootstrap.py --check
python -m unittest discover -s tests -v
node --test tests/browser.test.cjs
python -m pip install playwright==1.66.1
CHROME_CHANNEL=chrome python tests/e2e.py
```

The browser test needs Chrome. On PowerShell set `$env:CHROME_CHANNEL = "chrome"` before running the script.

### Measuring quality on private clips

Run `python tools/evaluate.py` to measure the bundled demo. To evaluate a recording with independent annotations, run `python tools/evaluate.py clip.mp4 --reference reference.json`. Optional `--lang mn` and `--track 1` select the language and second audio track. Evaluation uses temporary output and the local models. Keep private recordings and references outside version control.

Use a short reference per clip with times in seconds. The example below illustrates the schema.

```json
{"turns":[
  {"speaker":"a","start":0.5,"end":1.9,"text":"Сайн уу"},
  {"speaker":"b","start":2.1,"end":3.5,"text":"Hello there"}
]}
```

Use consented speech in both languages, separate game and chat tracks, overlapping speakers, language switches and isolated vocals. The demo alone cannot estimate real-world accuracy. Reported WER and CER are fractions. Turn pairs are matched greedily by greatest positive overlap. Onset error covers matched pairs, while speaker accuracy counts unmatched labeled turns as misses and optimizes one-to-one anonymous speaker labels. Leave out `speaker` for unlabelled turns. Up to ten speakers are supported in a reference comparison. On Unix the worker and largest child peak memory figures are separate high-water marks.
