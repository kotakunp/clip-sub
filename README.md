# tinyasr-mn — local speech tools (Mongolian + English)

Two local tools in one project, both running on CPU with no cloud calls:

1. **Squad Transcript** — a drag-and-drop local web page for gaming clips: transcribes what is being said,
   detects who is speaking in a voice-chat mix and colors every speaker, with a click-to-seek player and
   HTML / SRT / VTT / TXT / JSON export. → [Gaming clip transcriber (web app)](#gaming-clip-transcriber-web-app)
2. **`tinyasr-mn` CLI** — transcribes any audio/video with TinyASR and writes timed lyrics (LRC, enhanced LRC,
   ASS karaoke, SRT, JSON, TXT). Built for Mongolian karaoke; also handles English and `--lang auto`.
   → [Karaoke / timed lyrics (CLI)](#karaoke--timed-lyrics-cli)

Both use [TinyASR](https://github.com/dkaraush/tinyasr) (~35 MB INT4 models, word-level timestamps, built-in Silero
VAD, optional `tinypar` line-break model) and ffmpeg for decoding.

---

## Gaming clip transcriber (web app)

Drop a clip on the page → see who said what, in color.

### One-time setup

Already done in this workspace; repeat these steps on a fresh machine:

```powershell
# 1. Python packages for speaker detection (sherpa-onnx also brings numpy)
python -m pip install sherpa-onnx numpy

# 2. Recognizer models in models/ (mn.tzf from the original mn.tzf.gz, en.tzf + tinylid.bin from TinyASR)
#    models/en.tzf       <- gunzip of https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-es-it-pt.tzf.gz
#    models/tinylid.bin  <- gunzip of tinyasr/models/tinylid.bin.gz
#    models/mn.tzf, silero_vad.onnx, tinypar.tpar are already documented below.

# 3. Speaker-diarization models in models/diarization/
New-Item -ItemType Directory -Force models/diarization, models/cache | Out-Null
curl.exe -sL -o models/diarization/3dspeaker_eres2net_base.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
curl.exe -sL -o models/cache/seg.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
tar -xjf models/cache/seg.tar.bz2 -C models/diarization
Remove-Item -Recurse -Force models/cache
```

Also needed: `ffmpeg`/`ffprobe` on `PATH`, and the CLI binary built (`cargo build --release`).

### Run

```powershell
python webapp\server.py
# or double-click start-webapp.cmd
```

It starts a local server on `http://127.0.0.1:8765/` and opens the page in your browser. Press `Ctrl+C` to stop.

| Option | Default | Meaning |
|---|---|---|
| `--port <n>` | `8765` | Port for the local server (bound to `127.0.0.1` only) |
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
   - **Click a speaker chip** in the legend to dim/mute that speaker's lines (to read one person's part).
   - **Export**: standalone colored `HTML`, `SRT`, `VTT` (`<v Speaker>` voice tags, colors follow the timestamps in
     players that support them), `TXT`, `JSON` (turns, speakers, word timings), or **Copy text**.
4. **← New clip** resets; dropping another file at any time starts it right away.

Everything stays on this PC: uploads and temp files live in `webapp/work/<id>/` (cleared at the next server start)
and are only served to the local page.

### How it works

1. The page uploads the raw file (`POST /api/clips`) and polls `GET /api/clips/<id>` every 300 ms; jobs run one at a
   time on a worker thread (a second clip shows *Queued…* until the first finishes).
2. `ffmpeg` decodes the file to 16 kHz mono PCM (also used for the browser preview: mkv/mov/avi… get an
   H.264/AAC mp4 transcode in `webapp/work/<id>/playback.mp4`; audio-only files use an `<audio>` player).
3. `tinyasr-mn.exe <clip> --lang auto -f json -o transcript.json -q` produces line + word timings
   (`tinylid` + the first 30 s of speech picks `en` or `mn`).
4. `sherpa-onnx` offline diarization runs on the PCM: pyannote segmentation 3.0 + 3D-Speaker ERes2Net embeddings +
   fast clustering → `(start, end, speaker)` segments.
5. Every recognized word is assigned to the speaker whose segment overlaps it most (midpoint / nearest-segment
   fallbacks, gap filling from neighbours). Words are grouped into turns: a new turn starts when the speaker changes
   or when the pause reaches `--gap` seconds. Speakers are numbered in order of first appearance; the page assigns
   colors and lets you rename/mute them.
6. `/media/<id>` streams the uploaded file with HTTP `Range` support so seeking works.

API in short: `POST /api/clips` (raw body, `X-Filename: <url-encoded name>`) → `{"id"}`;
`POST /api/demo`; `GET /api/clips/<id>` → `{status: queued|running|done|error, stage, progress, result, error}`;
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
- `webapp/work/` is wiped at every server start; exported files are the way to keep results.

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

Requirements: the release binary is already built at `target/release/tinyasr-mn.exe`, `ffmpeg` is on `PATH`, and the
model files are in `models/` (`mn.tzf`, `en.tzf`, `tinylid.bin`, `silero_vad.onnx`, `tinypar.tpar`).

```powershell
# Simplest: writes "song (vocals).lrc" next to the input
.\target\release\tinyasr-mn.exe "song (vocals).mp3"

# Full karaoke set into a folder
.\target\release\tinyasr-mn.exe "song (vocals).mp3" -f lrc,elrc,ass --out-dir lyrics

# Subtitles for a video, shifted by half a second
.\target\release\tinyasr-mn.exe live.mp4 -f srt --offset 0.5

# Enhanced LRC with metadata and known names/words as context hints
.\target\release\tinyasr-mn.exe vocals.flac -f elrc --title "Дууны нэр" --artist "Дууч" `
    --hotword "Улаанбаатар" --context "Дууны нэр: ...; Дууч: ..."

# Detect English vs Mongolian automatically, then transcribe
.\target\release\tinyasr-mn.exe clip.mp4 --lang auto -f srt
```

Run `tinyasr-mn --help` for the full option list. Language options: `--lang <code>` (default `mn`), `--lang auto`
(pick among the `<code>.tzf` models present in the model dir, or `--langs en,mn`), `--tinylid <path>`.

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

The only Rust dependency is the vendored `tinyasr` crate in `tinyasr/` (sparse clone of upstream, Apache-2.0).
`tinyasr` compiles with plain `cargo` on MSVC/GNU/Linux/macOS — no C compiler or external crates needed.

### Models

`models/` is looked up relative to the current directory, next to the executable (or up to 3 parent folders), or via
`--model-dir` / the `TINYASR_MODEL_DIR` environment variable.

| File | Size | Source |
|---|---|---|
| `models/mn.tzf` | 41 MB | decompressed `mn.tzf.gz` (Mongolian recognizer) |
| `models/en.tzf` | 35 MB | decompressed `en-es-it-pt.tzf.gz` from Hugging Face (multilingual pack, used with `--lang en`) |
| `models/tinylid.bin` | 4.2 MB | decompressed `tinyasr/models/tinylid.bin.gz` (spoken-language ID for `--lang auto`) |
| `models/silero_vad.onnx` | 2.2 MB | decompressed `models/silero_vad.onnx.gz` from the tinyasr repo |
| `models/tinypar.tpar` | 0.8 MB | decompressed `models/tinypar.tpar.gz` from the tinyasr repo (optional line breaks) |
| `models/diarization/sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | 5.7 MB | sherpa-onnx speaker-segmentation release |
| `models/diarization/3dspeaker_eres2net_base.onnx` | 37.8 MB | sherpa-onnx speaker-recognition release (3D-Speaker ERes2Net) |

The ASR/VAD/paragraph/tinylid files were produced by gunzipping the files from the tinyasr repository / Hugging Face
(`TelegramMessenger/TinyASR`). To re-create the first three from the `.gz` files:

```powershell
python -c "import gzip,shutil; [shutil.copyfileobj(gzip.open(s,'rb'), open(d,'wb'), 1<<20) for s,d in [('mn.tzf.gz','models/mn.tzf'), ('tinyasr/models/silero_vad.onnx.gz','models/silero_vad.onnx'), ('tinyasr/models/tinypar.tpar.gz','models/tinypar.tpar')]]"
```

Other languages: download the matching `.tzf.gz` from the [TinyASR model list](https://huggingface.co/TelegramMessenger/TinyASR),
gunzip it into `models/` and pass `--lang <code>` (or `--model <path>` when the pack covers several languages, e.g.
`en-es-it-pt.tzf` with `--lang es`).

### How the CLI works

1. `ffmpeg` decodes the input to 16 kHz mono float PCM (streamed from a pipe).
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
tinyasr-mn/
├─ src/main.rs           CLI: decoding, line building, LRC/ELRC/SRT/ASS/JSON/TXT renderers, --lang auto (tinylid)
├─ webapp/
│  ├─ server.py          local web app server: upload API, job queue, ffmpeg + TinyASR + sherpa-onnx pipeline
│  ├─ static/            index.html, style.css, app.js (the drag-and-drop page, no dependencies/build step)
│  └─ work/              temp uploads & previews (recreated at server start)
├─ start-webapp.cmd      double-click launcher for the web app
├─ demo/                 gaming-clip-demo.mp4 (synthetic 3-voice demo clip)
├─ models/               mn.tzf, en.tzf, tinylid.bin, silero_vad.onnx, tinypar.tpar, diarization/*.onnx
├─ examples/             sample CLI outputs (banzan-gitar.lrc / .karaoke.lrc / .ass / .srt / .json)
├─ tools/score.py        WER / CER scorer against reference lyrics (Python, stdlib only)
├─ tinyasr/              sparse clone of https://github.com/dkaraush/tinyasr (src, include, Cargo.toml, 3 model .gz)
├─ mn.tzf.gz             original compressed Mongolian model
└─ target/release/tinyasr-mn.exe
```
