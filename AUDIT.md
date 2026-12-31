# Clip-sub project audit

> **Follow-up** — The findings below describe the original checkout. The fixes, regression tests and [deployment guide](DEPLOY.md) are now in the repository. See [validation](README.md#validation) to repeat the checks. The Mac speaker-matching benchmark with 7,200 words and 1,200 segments fell from 1.135 s to 0.015 s in a single rerun. These timings measure grouping alone. Independently labeled real-world recordings remain necessary to assess recognition quality.

Reviewed commit `0b0a2cf` on Apple silicon macOS. The first release priority is to protect original media and active jobs. The next is to make recognition, speaker labels, playback and exported timestamps agree on which audio the user heard.

## How the pieces fit

- [Bootstrap](bootstrap.py) checks Python packages, seven model files, the native recognizer and FFmpeg. The repository also ships a Windows x64 executable.
- [The Rust CLI](src/main.rs) decodes audio, optionally identifies the language, feeds 40 ms frames to [vendored TinyASR](tinyasr/src/lib.rs), splits words into lines and writes six formats. Its JSON is the interface to the web app.
- [The Python server](webapp/server.py) queues local uploads on one worker. It separately decodes the media, optionally makes a preview, runs the CLI, then uses sherpa-onnx to detect speakers. It assigns words to speakers by time overlap and groups them into turns.
- [The browser](webapp/static/app.js) polls the job, plays local media, highlights words and builds five exports. Renaming changes the exported speaker names. Muting only dims the transcript.

Keep the local CPU workflow, simple browser client and CLI JSON interface. The two products share word timestamps but need different grouping rules. Karaoke lines and conversational turns are useful distinct outputs.

## Fix first

### 1. Protect the input and existing captions

**Reproduced.** With a disposable copy of the demo as both the input and the SRT output, the CLI exited successfully and the MP4 became plain text. [The output loop](src/main.rs#L1056-L1080) writes directly to the destination. A default export can also overwrite previously edited captions with the same stem.

Resolve and check all destinations before recognition. Reject the same file as input even through a link. Require explicit overwrite permission for existing exports, write to a temporary sibling, then replace on success. Check that a collision in a multi-format request leaves all originals byte-for-byte intact.

### 2. Isolate server work directories

**Reproduced over loopback.** A range request for the first server's queued demo returned HTTP 206. Launching a second instance on the occupied port failed as expected, but the same request then returned 404. The job failed because its input had disappeared. [Startup](webapp/server.py#L708-L740) clears the shared work directory before binding. Different ports also share that directory.

Bind first, then create a private run directory. Clean only this instance's files on shutdown and reclaim abandoned directories only after checking ownership and liveness. Test both a failed second bind and two successful servers on different ports. The first job must still finish and seek in both cases.

### 3. Select one audio track and preserve the playback timeline

**Reproduced with two derived fixtures.**

| Fixture | Observed | Acceptance check |
| --- | --- | --- |
| 12-second audio-only Matroska file with mono demo speech first and silent stereo second, neither marked default | Rust decoded speech, Python decoded silence. The app returned 27 words, zero speakers and `has_video=true` for an audio-only preview. | All stages use the same track. The player is audio-only. Choosing the silent track gives a clear no-speech result. |
| Demo video with the audio delayed by 3 seconds | The first word moved from 1.20 s to 1.28 s. The audio stream began at 2.936 s while the video began at zero. | The cue and click-to-seek position move by about 3 seconds, within a small codec and alignment tolerance. |

[Rust](src/main.rs#L394-L404) explicitly selects the first audio track. [Python decoding and preview generation](webapp/server.py#L154-L192) let FFmpeg choose. [The worker](webapp/server.py#L375-L388) treats every successful MP4 conversion as video. Raw PCM also loses the original presentation timestamps.

Use ffprobe once to inspect streams, start times and codecs. Pick a track explicitly, show a selector for multi-track captures, and apply that choice to every stage including playback. For direct playback, account for the selected stream's position relative to the player timeline. For a generated preview, verify its timeline too. Keep recognition and speaker detection in the same time base and apply the timeline adjustment once. Test delayed audio, nonzero container start, audio-only media and separate game/chat tracks.

### 4. Prevent a stalled decoder from blocking the queue

**Reproduced with a controlled decoder stub.** A stand-in for FFmpeg wrote about 1 MB of diagnostic text to stderr before exiting. Both forced English and automatic language mode were still blocked at the three-second test timeout. This tests pipe handling under heavy error output. The real demo decoded normally.

[The CLI](src/main.rs#L416-L434) drains stdout and waits before reading stderr. [Streaming recognition](src/main.rs#L511-L564) follows the same pattern. If the stderr pipe fills, the child cannot finish and the parent can wait indefinitely. [The server](webapp/server.py#L199-L205) allows up to two hours for this step on its only worker.

Drain stderr concurrently into a bounded tail, preserve the exit status, and reap the child on error or cancellation. Repeat the stub test for both modes and verify that the next job starts promptly.

## Correctness and usability

| Finding | Evidence and recommendation |
| --- | --- |
| Short words lose their highlight | I ran [syncPlayback](webapp/static/app.js#L448-L489) in Node with the demo result and simulated playback. Sampling every 10 ms from each word's start to the next onset, 11 of 80 words never lit during their interval. The first match wins even when the previous word's 220 ms hold extends beyond the next onset. Select the latest started word, reserve the hold for a gap or final word, and test forward and backward seeks. |
| Negative offsets stack cues | `--offset -10` on the demo yielded three overlapping SRT cues at zero. [The clamp](src/main.rs#L749-L751) and [display end calculation](src/main.rs#L819-L832) lose the order of cues shifted before zero. Discard fully elapsed cues, trim partial ones and check ordering after rounding. Also reject nonfinite numbers. `--offset inf` exited successfully with invalid JSON. |
| Setup can report a working engine on the wrong platform | On this unbuilt Mac checkout, [server discovery](webapp/server.py#L48-L64) selected the bundled Windows executable. [Health](webapp/server.py#L544-L555) checks only file existence for the engine. Gate bundled executables by platform, verify `--version` once on startup and share readiness checks with bootstrap. Check NumPy independently because decoding imports it even when speaker detection is disabled. |
| Two documented options silently conflict | [The CLI example](src/main.rs#L75-L80) supplies both hotwords and context. [Recognition](src/main.rs#L498-L503) ignores context when hotwords exist. Combine them if supported or reject the pairing with a clear message. |
| The accuracy scorer drops numeric subtitles | A one-cue SRT containing only `123` yielded empty text. [The parser](tools/score.py#L34-L48) discards numeric lines even after the timing line. Strip only the cue index before the timestamp. Add numeric, Cyrillic and mixed-script fixtures. |

For gaming clips, add a way to **correct a word or reassign a turn** before export. Keep the original word timings and update every export from the same corrected data. Start with per-clip language selection and the existing CLI hotword option for names and slang. Show uncertain or distant speaker matches as unknown instead of [filling arbitrarily long gaps](webapp/server.py#L295-L312). Rename the speaker action to “Dim” and expose its toggle state to assistive technology.

## Performance and storage

- **Decode once for the web pipeline.** [Python](webapp/server.py#L371-L395) decodes the entire audio to a temporary file and loads it into memory. In auto mode, [Rust](src/main.rs#L416-L434) decodes all audio for language identification and [decodes again](src/main.rs#L509-L520) for recognition. One hour at 16 kHz mono float32 takes about 220 MiB per full buffer. Give the CLI a PCM input mode backed by a shared temporary file and retain the 40 ms feed. [Language detection](tinyasr/src/lid/mod.rs#L410-L461) can stop scanning once it has enough speech, while allowing long silent introductions.
- **Bound retained work.** The [4 GiB per-upload limit](webapp/server.py#L81-L94) leaves the queue, total disk use and decoded duration unbounded. [Starting another clip](webapp/static/app.js#L139-L168) invalidates UI callbacks while the old upload or job continues. Add cancellation, a queue limit, a disk budget, and expiry for completed jobs. Avoid removing media still in use. Surface retention and a delete action in the UI.
- **Optimize speaker matching when supporting long recordings.** [The nested scan](webapp/server.py#L281-L300) compares every word to every segment. On synthetic ordered data with three speakers, doubling both counts roughly quadrupled runtime. A moving window over sorted segments can preserve greatest-overlap behavior. Keep tests for ties, overlapping voices and words in gaps.

| Words | Segments | Time in `build_turns` |
| ---: | ---: | ---: |
| 900 | 150 | 0.019 s |
| 1,800 | 300 | 0.074 s |
| 3,600 | 600 | 0.282 s |
| 7,200 | 1,200 | 1.135 s |

These single-run measurements isolate grouping. For short clips, spend performance effort on speaker detection first.

I timed two calls to `diarize` per thread count with the same decoded demo, resetting the model between settings. The second calls took 11.17 s with one thread, 7.22 s with two, 5.02 s with four and 4.91 s with eight. All eight runs produced identical grouped turns. Four threads came within 0.11 s of eight on this Mac. Keep the current default until testing other CPUs. Expose a lower thread setting for people recording or playing at the same time.

## Verification and release plan

**What passed.** The release build and `python bootstrap.py --check` passed in an isolated copy with Cargo 1.96, Python 3.12.13, NumPy 2.6.0, sherpa-onnx 2.0.4 and FFmpeg 9.1. The default system Python was 3.9 and Homebrew Cargo could not load its libgit2 dependency, so I used an existing rustup toolchain and a temporary virtual environment.

- The 40.9-second English demo produced 80 words in 14 CLI lines and 13 web turns with three speakers. The full worker took 5.1 s in one run. Three seconds of silence produced a clear CLI failure.
- All six CLI formats were generated. Normalized text matched across TXT, LRC, enhanced LRC, SRT and JSON. The browser script passed `node --check` and all five export builders produced output in Node.
- Root `cargo test --locked --offline` ran **zero tests**. Running the vendored crate separately passed 31 unit tests and two documentation tests. Clippy reported 11 CLI warnings plus an unused vendored field. The root CLI needs formatting to pass `cargo fmt --check`.

**Limits.** The demo validates the pipeline and counts. It has no checked-in independently labeled reference for word accuracy or speaker attribution. I loaded the Mongolian model but did not score Mongolian speech or singing. I did not test Windows launchers, Linux, actual browser rendering or playback in external subtitle players.

**Suggested order of work**

1. Ship input protection, isolated work directories and concurrent decoder diagnostics with regression tests. Add CI for the root CLI, vendored crate, Python and browser logic. Use a fresh temporary work directory for every test.
2. Fix track selection, timing and highlighting. Generate the two media fixtures from the bundled demo in CI. Run an end-to-end browser check for upload, seek, rename and export. Include a failed job followed by a successful one.
3. Make setup reproducible. Record tested Python dependency versions, model and executable checksums, source revisions and the Windows binary's build commit. [Bootstrap](bootstrap.py#L215-L251) currently compares model sizes and [installs a moving FFmpeg release](bootstrap.py#L339-L364). Verify artifacts before installation. Update the [manual recovery instructions](README.md#L275-L280) that refer to an absent root `mn.tzf.gz`.
4. Build a small, consented evaluation set for English and Mongolian speech, overlapping chat, code-switching and isolated vocals. Measure word and character errors, speaker attribution after matching anonymous labels, cue timing error, elapsed time and peak memory. Use these results to judge model changes and the value of manual corrections.
