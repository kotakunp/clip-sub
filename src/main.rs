//! tinyasr-mn — turn a Mongolian song (or any recording) into timed lyrics.
//!
//! Pipeline: ffmpeg decodes the input to 16 kHz mono f32 -> TinyASR `Transcription` (with Silero VAD and the
//! optional `tinypar` paragraph / line-break model) yields words with start/end times -> words are grouped into
//! lines -> written out as LRC, enhanced (word-timed) LRC, SRT, ASS karaoke, JSON or plain text.

mod output;
use std::fs;
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use tinyasr::{Models, Transcription, Word};

const VERSION: &str = env!("CARGO_PKG_VERSION");

const HELP: &str = "\
tinyasr-mn — karaoke / timed-lyrics generator (TinyASR, Mongolian model)

USAGE:
    tinyasr-mn <AUDIO> [OPTIONS]

ARGS:
    <AUDIO>                 Any audio or video file ffmpeg can read (mp3, wav, flac, m4a, opus, mp4, ...).
                            For best results on a song, feed the vocal stem (e.g. a UVR / Mel-RoFormer vocal).

OUTPUT:
    -f, --format <LIST>     Comma-separated: lrc, elrc, srt, ass, json, txt   [default: lrc]
                              lrc   line-timed lyrics (plays in almost any player)
                              elrc  enhanced LRC with <mm:ss.xx> word timing (karaoke highlighting)
                              srt   subtitles (one cue per line)
                              ass   ASS karaoke subtitles with \\kf word sweeps (VLC, mpv, Aegisub)
                              json  line + word timings for further processing
                              txt   plain text
    -o, --out <PATH>        Output file (or '-' for stdout). Only valid with a single format.
                            Default: next to the input: <stem>.lrc, <stem>.karaoke.lrc, <stem>.srt, ...
    --force                 Replace existing exports (never the input)
    --out-dir <DIR>         Write all outputs into this directory instead (created if missing).
    --title <TEXT>          [ti:...] tag in LRC output
    --artist <TEXT>         [ar:...] tag in LRC output
    --album <TEXT>          [al:...] tag in LRC output
    --offset <SECONDS>      Shift all timestamps by this amount (e.g. -1.5 if audio has a late intro) [default: 0]

LINE BREAKING:
    --max-line <CHARS>      Maximum characters per lyric line; longer lines are split at pauses / punctuation
                            [default: 42, 0 = never split]
    --gap <SECONDS>         A silence between two words at least this long starts a new line [default: 1.5]

MODEL / ENGINE:
    --lang <CODE>           Language code of the model, or 'auto' to detect it with tinylid among the
                            languages that have a <code>.tzf model in the model directory [default: mn]
    --tinylid <PATH>        Spoken-language-ID model for --lang auto. Default: <model-dir>/tinylid.bin
    --langs <LIST>          Comma-separated candidate languages for --lang auto
                            [default: every <code>.tzf in the model directory, e.g. en,mn]
    --model <PATH>          Recognizer file (.tzf). Default: <model-dir>/<lang>.tzf
    --model-dir <DIR>       Where mn.tzf, silero_vad.onnx and tinypar.tpar live.
                            Default: $TINYASR_MODEL_DIR, ./models, or models next to the executable.
    --vad <PATH>            Silero VAD ONNX file. Default: <model-dir>/silero_vad.onnx
    --para <PATH>           Paragraph / line-break model (.tpar). Default: <model-dir>/tinypar.tpar if present
    --no-para               Disable the paragraph model (lines are then formed from sentences and pauses)
    --beam <N>              Beam width of the full-context pass; 1 = greedy/fastest [default: 4]
    --threads <N>           Worker threads [default: min(logical cores, 8)]

CONTEXT BIASING (helps with names, slang, unusual words):
    --hotword <PHRASE>      Bias toward this phrase; may be repeated
    --hotwords <FILE>       File with one hotword / phrase per line ('#' comments allowed)
    --context <TEXT>        Free text (e.g. song title, artist, known lyric snippet) to bias toward
    --context-file <FILE>   Same, read from a UTF-8 file

MISC:
    -q, --quiet             No summary / progress on stderr
    --progress              Show decode progress on stderr
    -h, --help              Show this help
    -V, --version           Show version

EXAMPLES:
    tinyasr-mn \"song (vocals).mp3\"                        -> song (vocals).lrc
    tinyasr-mn song.wav -f lrc,elrc,ass --out-dir lyrics/ -> lyrics/song.lrc, .karaoke.lrc, .ass
    tinyasr-mn live.mp4 -f srt --offset 0.5
    tinyasr-mn cover.flac -f elrc --title \"Song\" --artist \"Singer\"
    tinyasr-mn vocals.mp3 -f lrc,elrc --hotword \"Улаанбаатар\" --context \"Дууны нэр: ...\"
";

// ---------------------------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------------------------

struct Args {
    input: PathBuf,
    formats: Vec<Format>,
    out: Option<String>,
    out_dir: Option<PathBuf>,
    title: Option<String>,
    artist: Option<String>,
    album: Option<String>,
    offset: f64,
    max_line: usize,
    gap: f64,
    lang: String,
    tinylid: Option<PathBuf>,
    langs: Option<String>,
    model: Option<PathBuf>,
    model_dir: Option<PathBuf>,
    vad: Option<PathBuf>,
    para: Option<PathBuf>,
    no_para: bool,
    beam: usize,
    threads: usize,
    hotwords: Vec<String>,
    hotwords_file: Option<PathBuf>,
    context: Option<String>,
    context_file: Option<PathBuf>,
    quiet: bool,
    progress: bool,
    force: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Format {
    Lrc,
    Elrc,
    Srt,
    Ass,
    Json,
    Txt,
}

impl Format {
    fn parse(s: &str) -> Result<Format, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lrc" => Ok(Format::Lrc),
            "elrc" | "karaoke" | "klrc" => Ok(Format::Elrc),
            "srt" => Ok(Format::Srt),
            "ass" | "ssa" => Ok(Format::Ass),
            "json" => Ok(Format::Json),
            "txt" | "text" => Ok(Format::Txt),
            other => Err(format!(
                "unknown format '{other}' (expected lrc, elrc, srt, ass, json or txt)"
            )),
        }
    }

    fn suffix(self) -> &'static str {
        match self {
            Format::Lrc => ".lrc",
            Format::Elrc => ".karaoke.lrc",
            Format::Srt => ".srt",
            Format::Ass => ".ass",
            Format::Json => ".json",
            Format::Txt => ".txt",
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() {
        return Err("no input audio given (try --help)".into());
    }
    let mut input: Option<PathBuf> = None;
    let mut formats: Option<Vec<Format>> = None;
    let mut args = Args {
        input: PathBuf::new(),
        formats: Vec::new(),
        out: None,
        out_dir: None,
        title: None,
        artist: None,
        album: None,
        offset: 0.0,
        max_line: 42,
        gap: 1.5,
        lang: "mn".into(),
        tinylid: None,
        langs: None,
        model: None,
        model_dir: None,
        vad: None,
        para: None,
        no_para: false,
        beam: 4,
        threads: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8),
        hotwords: Vec::new(),
        hotwords_file: None,
        context: None,
        context_file: None,
        quiet: false,
        progress: false,
        force: false,
    };

    let mut i = 0;
    let mut only_positional = false;
    while i < raw.len() {
        let a = &raw[i];
        i += 1;
        if only_positional {
            set_input(&mut input, a)?;
            continue;
        }
        if a == "--" {
            only_positional = true;
            continue;
        }
        if a == "-h" || a == "--help" {
            print!("{HELP}");
            std::process::exit(0);
        }
        if a == "-V" || a == "--version" {
            println!("tinyasr-mn {VERSION}");
            std::process::exit(0);
        }
        if a == "-q" || a == "--quiet" {
            args.quiet = true;
            continue;
        }
        if a == "--force" {
            args.force = true;
            continue;
        }
        if a == "--progress" {
            args.progress = true;
            continue;
        }
        if a == "--no-para" {
            args.no_para = true;
            continue;
        }

        // split --key=value
        let (key, inline): (&str, Option<String>) = if a.starts_with("--") {
            match a.split_once('=') {
                Some((k, v)) => (k, Some(v.to_string())),
                None => (a.as_str(), None),
            }
        } else {
            (a.as_str(), None)
        };

        // fetch a value for an option, either inline (--key=val) or from the next argument
        let mut value = |what: &str| -> Result<String, String> {
            if let Some(v) = inline.clone() {
                return Ok(v);
            }
            if i < raw.len() {
                let v = raw[i].clone();
                i += 1;
                Ok(v)
            } else {
                Err(format!("option {what} needs a value"))
            }
        };

        match key {
            "-o" | "--out" => args.out = Some(value("--out")?),
            "--out-dir" => args.out_dir = Some(PathBuf::from(value("--out-dir")?)),
            "-f" | "--format" => {
                let v = value("--format")?;
                let mut list = Vec::new();
                for part in v.split(',') {
                    let f = Format::parse(part)?;
                    if !list.contains(&f) {
                        list.push(f);
                    }
                }
                if list.is_empty() {
                    return Err("--format needs at least one format".into());
                }
                formats = Some(list);
            }
            "--title" => args.title = Some(value("--title")?),
            "--artist" => args.artist = Some(value("--artist")?),
            "--album" => args.album = Some(value("--album")?),
            "--offset" => {
                let v = value("--offset")?;
                args.offset = v
                    .parse()
                    .map_err(|_| format!("invalid --offset '{v}' (seconds expected)"))?;
            }
            "--max-line" => {
                let v = value("--max-line")?;
                args.max_line = v
                    .parse()
                    .map_err(|_| format!("invalid --max-line '{v}' (characters expected)"))?;
            }
            "--gap" => {
                let v = value("--gap")?;
                args.gap = v
                    .parse()
                    .map_err(|_| format!("invalid --gap '{v}' (seconds expected)"))?;
                if args.gap < 0.0 {
                    return Err("--gap must not be negative".into());
                }
            }
            "--lang" => args.lang = value("--lang")?,
            "--tinylid" => args.tinylid = Some(PathBuf::from(value("--tinylid")?)),
            "--langs" => args.langs = Some(value("--langs")?),
            "--model" => args.model = Some(PathBuf::from(value("--model")?)),
            "--model-dir" => args.model_dir = Some(PathBuf::from(value("--model-dir")?)),
            "--vad" => args.vad = Some(PathBuf::from(value("--vad")?)),
            "--para" => args.para = Some(PathBuf::from(value("--para")?)),
            "--beam" => {
                let v = value("--beam")?;
                args.beam = v
                    .parse()
                    .map_err(|_| format!("invalid --beam '{v}' (positive integer expected)"))?;
                if args.beam == 0 {
                    return Err("--beam must be at least 1".into());
                }
            }
            "--threads" => {
                let v = value("--threads")?;
                args.threads = v
                    .parse()
                    .map_err(|_| format!("invalid --threads '{v}' (positive integer expected)"))?;
                if args.threads == 0 {
                    return Err("--threads must be at least 1".into());
                }
            }
            "--hotword" => args.hotwords.push(value("--hotword")?),
            "--hotwords" => args.hotwords_file = Some(PathBuf::from(value("--hotwords")?)),
            "--context" => args.context = Some(value("--context")?),
            "--context-file" => args.context_file = Some(PathBuf::from(value("--context-file")?)),
            _ if key.starts_with('-') && key != "-" => {
                return Err(format!("unknown option '{a}' (try --help)"));
            }
            _ => set_input(&mut input, a)?,
        }
    }

    args.input = input.ok_or("no input audio given (try --help)")?;
    args.formats = formats.unwrap_or_else(|| vec![Format::Lrc]);
    if args.out.is_some() && args.formats.len() > 1 {
        return Err(
            "-o/--out can only be used with a single format (use --out-dir for several)".into(),
        );
    }
    if args.out.is_some() && args.out_dir.is_some() {
        return Err("-o/--out and --out-dir cannot be used together".into());
    }
    Ok(args)
}

fn set_input(input: &mut Option<PathBuf>, a: &str) -> Result<(), String> {
    if input.is_some() {
        return Err(format!(
            "unexpected extra argument '{a}' (only one input file is accepted)"
        ));
    }
    *input = Some(PathBuf::from(a));
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------
// Model discovery
// ---------------------------------------------------------------------------------------------------------------

fn find_model_dir(args: &Args) -> Result<PathBuf, String> {
    if let Some(d) = &args.model_dir {
        return Ok(d.clone());
    }
    if let Some(m) = &args.model {
        if let Some(p) = m.parent() {
            if p.is_dir() {
                return Ok(p.to_path_buf());
            }
        }
    }
    if let Ok(d) = std::env::var("TINYASR_MODEL_DIR") {
        if !d.is_empty() && Path::new(&d).is_dir() {
            return Ok(PathBuf::from(d));
        }
    }
    let mut candidates = vec![PathBuf::from("models")];
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        for _ in 0..3 {
            if let Some(d) = dir {
                candidates.push(d.join("models"));
                dir = d.parent();
            }
        }
    }
    candidates
        .iter()
        .find(|c| c.join("silero_vad.onnx").is_file() || c.join("tinypar.tpar").is_file())
        .or_else(|| candidates.iter().find(|c| c.is_dir()))
        .cloned()
        .ok_or_else(|| {
            "cannot find the model directory; pass --model-dir <dir> or set TINYASR_MODEL_DIR"
                .to_string()
        })
}

// ---------------------------------------------------------------------------------------------------------------
// Audio decoding (ffmpeg -> 16 kHz mono f32 on stdout)
// ---------------------------------------------------------------------------------------------------------------

/// ffmpeg from PATH, or the copy downloaded by bootstrap.py into `tools/ffmpeg/` (relative to the current
/// directory or up to four parent folders of the executable).
fn find_ffmpeg() -> PathBuf {
    let name = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    let mut candidates = vec![PathBuf::from("tools").join("ffmpeg").join(name)];
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent();
        for _ in 0..4 {
            if let Some(d) = dir {
                candidates.push(d.join("tools").join("ffmpeg").join(name));
                dir = d.parent();
            }
        }
    }
    candidates
        .into_iter()
        .find(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("ffmpeg"))
}

fn spawn_ffmpeg(input: &Path) -> Result<std::process::Child, String> {
    let mut cmd = Command::new(find_ffmpeg());
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-i"])
        .arg(input)
        .args([
            "-map",
            "0:a:0",
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-acodec",
            "pcm_f32le",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd.spawn().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            "ffmpeg was not found in PATH; install ffmpeg (https://ffmpeg.org) and make sure `ffmpeg` runs".to_string()
        } else {
            format!("failed to start ffmpeg: {e}")
        }
    })
}

/// Decode the whole input to 16 kHz mono f32 PCM (used for language detection, which looks at the first 30 s of
/// speech as a whole).
fn decode_pcm_all(args: &Args) -> Result<Vec<f32>, String> {
    let mut child = spawn_ffmpeg(&args.input)?;
    let mut stdout = child.stdout.take().expect("piped ffmpeg stdout");
    let mut bytes = Vec::new();
    stdout
        .read_to_end(&mut bytes)
        .map_err(|e| format!("reading ffmpeg output failed: {e}"))?;
    let status = child
        .wait()
        .map_err(|e| format!("waiting for ffmpeg failed: {e}"))?;
    if !status.success() {
        let mut err = String::new();
        if let Some(mut se) = child.stderr.take() {
            let _ = se.read_to_string(&mut err);
        }
        let err = err.trim();
        return Err(format!(
            "ffmpeg could not decode '{}'{}",
            args.input.display(),
            if err.is_empty() {
                String::new()
            } else {
                format!(": {err}")
            }
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// Spoken language identification with tinylid among the languages that have a `<code>.tzf` model (or the explicit
/// `--langs` list). Returns the chosen language code and its probability among the candidates.
fn detect_language(
    args: &Args,
    model_dir: &Path,
    vad_path: &Path,
) -> Result<(String, f32), String> {
    let candidates: Vec<String> = if let Some(list) = &args.langs {
        list.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    } else {
        let mut v: Vec<String> = Vec::new();
        if let Ok(rd) = fs::read_dir(model_dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("tzf") {
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        // plain language codes only, so multi-language packs like en-ru-uk are skipped
                        if stem.len() <= 3 && stem.chars().all(|c| c.is_ascii_alphabetic()) {
                            v.push(stem.to_string());
                        }
                    }
                }
            }
        }
        v.sort();
        v
    };
    if candidates.is_empty() {
        return Err("automatic language detection: no <lang>.tzf models found in the model directory (or pass --langs)".into());
    }

    let lid_path = args
        .tinylid
        .clone()
        .unwrap_or_else(|| model_dir.join("tinylid.bin"));
    if !lid_path.is_file() {
        return Err(format!(
            "tinylid model not found: {}\n  put tinylid.bin in the model directory or pass --tinylid <path>",
            lid_path.display()
        ));
    }

    let pcm = decode_pcm_all(args)?;
    if pcm.is_empty() {
        return Err("no audio could be decoded from the input".into());
    }
    let vad_bytes = fs::read(vad_path)
        .map_err(|e| format!("cannot read VAD model {}: {e}", vad_path.display()))?;
    let mut lid = tinyasr::lid::Model::from_file(&lid_path)
        .map_err(|e| format!("failed to load tinylid ({}): {e}", lid_path.display()))?;
    lid.set_vad(&vad_bytes)
        .map_err(|e| format!("failed to initialise VAD for tinylid: {e}"))?;
    lid.set_threads(args.threads);
    let refs: Vec<&str> = candidates.iter().map(|s| s.as_str()).collect();
    lid.detect(&pcm, &refs).ok_or_else(|| {
        "could not detect the spoken language (no speech found in the audio?)".to_string()
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Recognition
// ---------------------------------------------------------------------------------------------------------------

struct Recognized {
    words: Vec<Word>,
    duration: f64,
}

fn recognize(
    args: &Args,
    models: &Models,
    hotwords: &[String],
    context: &str,
) -> Result<Recognized, String> {
    let mut tr = Transcription::new(models, &args.lang, args.beam)
        .map_err(|e| format!("model/language error: {e}"))?;

    if !hotwords.is_empty() {
        let refs: Vec<&str> = hotwords.iter().map(|s| s.as_str()).collect();
        tr.set_context_phrases(&refs, 0.0);
    } else if !context.trim().is_empty() {
        tr.set_context(&[(context, 1.0)], 0.0);
    }

    // Feed the recognizer in fixed 40 ms frames (640 samples at 16 kHz = one model frame) and drain decoded pieces
    // after every push. This matches the streaming cadence the library expects: results are reproducible run to run
    // and continuous sung passages that span a 20 s piece are carried over correctly (larger pushes, e.g. 1 s, were
    // observed to drop such continuations). Memory stays bounded on long recordings.
    const CHUNK: usize = 640;
    let progress = args.progress && std::io::stderr().is_terminal();
    let mut child = spawn_ffmpeg(&args.input)?;
    let mut stdout = child.stdout.take().expect("piped ffmpeg stdout");
    let mut buf = vec![0u8; 1 << 16];
    let mut carry: Vec<u8> = Vec::new();
    let mut pending: Vec<f32> = Vec::new();
    let mut words: Vec<Word> = Vec::new();
    let mut last_progress = 0.0f32;

    loop {
        let n = stdout
            .read(&mut buf)
            .map_err(|e| format!("reading ffmpeg output failed: {e}"))?;
        if n == 0 {
            break;
        }
        carry.extend_from_slice(&buf[..n]);
        let full = carry.len() / 4 * 4;
        pending.extend(
            carry[..full]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        );
        carry.drain(..full);

        while pending.len() >= CHUNK {
            let block: Vec<f32> = pending.drain(..CHUNK).collect();
            tr.push(&block);
            while let Some(piece) = tr.next() {
                words.extend(piece);
            }
            if progress {
                let pos = tr.position();
                if pos - last_progress >= 1.0 {
                    last_progress = pos;
                    eprint!("\r  decoding… {pos:.0}s");
                    let _ = std::io::stderr().flush();
                }
            }
        }
    }
    if !pending.is_empty() {
        tr.push(&pending);
        while let Some(piece) = tr.next() {
            words.extend(piece);
        }
    }

    let status = child
        .wait()
        .map_err(|e| format!("waiting for ffmpeg failed: {e}"))?;
    if !status.success() {
        let mut err = String::new();
        if let Some(mut se) = child.stderr.take() {
            let _ = se.read_to_string(&mut err);
        }
        let err = err.trim();
        return Err(format!(
            "ffmpeg could not decode '{}'{}",
            args.input.display(),
            if err.is_empty() {
                String::new()
            } else {
                format!(": {err}")
            }
        ));
    }

    tr.finish();
    while let Some(piece) = tr.next() {
        words.extend(piece);
    }
    if progress {
        eprint!("\r                              \r");
        let _ = std::io::stderr().flush();
    }

    let duration = tr.duration() as f64;
    Ok(Recognized { words, duration })
}

// ---------------------------------------------------------------------------------------------------------------
// Line building
// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone)]
struct Line {
    words: Vec<Word>,
}

impl Line {
    fn start(&self) -> f64 {
        self.words.first().map(|w| w.start as f64).unwrap_or(0.0)
    }
    fn end(&self) -> f64 {
        self.words.last().map(|w| w.end as f64).unwrap_or(0.0)
    }
    fn text(&self) -> String {
        join_text(&self.words)
    }
}

fn join_text(words: &[Word]) -> String {
    let mut s = String::new();
    for (i, w) in words.iter().enumerate() {
        if i > 0 && !w.join {
            s.push(' ');
        }
        s.push_str(&w.text);
    }
    s
}

fn word_chars(w: &Word) -> usize {
    w.text.chars().count()
}

fn line_chars(words: &[Word]) -> usize {
    let mut n = 0;
    for (i, w) in words.iter().enumerate() {
        if i > 0 && !w.join {
            n += 1;
        }
        n += word_chars(w);
    }
    n
}

/// Does the word end a sentence (terminal punctuation, possibly followed by closing quotes/brackets)?
fn ends_sentence(text: &str) -> bool {
    let t = text
        .trim_end_matches(|c: char| matches!(c, '"' | '\'' | '»' | '”' | '’' | ')' | ']' | '}'));
    t.chars()
        .last()
        .is_some_and(|c| matches!(c, '.' | '!' | '?' | '…' | '。' | '！' | '？' | '؟' | '।'))
}

/// Does the word end a clause (punctuation where a line break reads naturally)?
fn ends_clause(text: &str) -> bool {
    if ends_sentence(text) {
        return true;
    }
    let t = text
        .trim_end_matches(|c: char| matches!(c, '"' | '\'' | '»' | '”' | '’' | ')' | ']' | '}'));
    t.chars().last().is_some_and(|c| {
        matches!(
            c,
            ',' | ';' | ':' | '—' | '–' | '-' | '、' | '，' | '；' | '：'
        )
    })
}

/// Group words into lines:
/// 1. `\n` / `\n\n` marker words from tinypar end a line.
/// 2. Long pauses (>= gap) and, without tinypar, sentence-ending punctuation end a line.
/// 3. Lines longer than max_line characters are split at the best pause / punctuation boundary.
fn build_lines(words: &[Word], has_para: bool, max_line: usize, gap: f64) -> Vec<Line> {
    // 1. split on paragraph markers
    let mut chunks: Vec<Vec<Word>> = Vec::new();
    let mut cur: Vec<Word> = Vec::new();
    for w in words {
        let is_marker = w.text == "\n" || w.text == "\n\n" || w.text == "\r\n";
        if is_marker {
            if !cur.is_empty() {
                chunks.push(std::mem::take(&mut cur));
            }
        } else if !w.text.trim().is_empty() {
            cur.push(w.clone());
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }

    // 2. split at pauses / sentence ends; 3. split overlong lines
    let mut out: Vec<Line> = Vec::new();
    for chunk in chunks {
        for part in split_natural(&chunk, has_para, gap) {
            split_long(&part, max_line, &mut out);
        }
    }
    out
}

fn split_natural(words: &[Word], has_para: bool, gap: f64) -> Vec<Vec<Word>> {
    let mut parts: Vec<Vec<Word>> = Vec::new();
    let mut cur: Vec<Word> = Vec::new();
    for w in words {
        if let Some(prev) = cur.last() {
            let pause = w.start as f64 - prev.end as f64;
            let big_pause = gap > 0.0 && pause >= gap;
            let sentence = !has_para && ends_sentence(&prev.text);
            if big_pause || sentence {
                parts.push(std::mem::take(&mut cur));
            }
        }
        cur.push(w.clone());
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

fn split_long(words: &[Word], max_line: usize, out: &mut Vec<Line>) {
    let mut rest: &[Word] = words;
    loop {
        if rest.is_empty() {
            break;
        }
        let total = line_chars(rest);
        if max_line == 0 || total <= max_line || rest.len() < 2 {
            out.push(Line {
                words: rest.to_vec(),
            });
            break;
        }

        // choose a split point k in 1..rest.len(): left = rest[..k], right = rest[k..]
        let mut best: Option<(usize, f64)> = None;
        let mut left_len = 0usize;
        let mut fallback: Option<usize> = None;
        for k in 1..rest.len() {
            left_len += word_chars(&rest[k - 1]);
            if !rest[k].join {
                left_len += 1; // space before next word
            }
            if fallback.is_none() && left_len > max_line {
                fallback = Some(k);
            }
            if left_len > max_line {
                continue;
            }
            let right_len = total.saturating_sub(left_len);
            let pause = (rest[k].start as f64 - rest[k - 1].end as f64)
                .max(0.0)
                .min(2.0);
            let mut score = pause * 1.5;
            if ends_clause(&rest[k - 1].text) {
                score += 2.0;
            }
            // prefer fuller left lines, but avoid leaving a tiny remainder
            score += 1.0 - (max_line - left_len) as f64 / max_line as f64;
            if right_len < (max_line as f64 * 0.35) as usize {
                score -= 1.0;
            }
            if best.is_none_or(|(_, s)| score > s) {
                best = Some((k, score));
            }
        }
        let k = best
            .map(|(k, _)| k)
            .or(fallback)
            .unwrap_or(rest.len() - 1)
            .clamp(1, rest.len() - 1);
        out.push(Line {
            words: rest[..k].to_vec(),
        });
        rest = &rest[k..];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------------------------------------------

fn shift(t: f64, offset: f64) -> f64 {
    (t + offset).max(0.0)
}

fn lrc_stamp(t: f64) -> String {
    let cs = (t.max(0.0) * 100.0).round() as u64;
    format!(
        "[{:02}:{:02}.{:02}]",
        cs / 6000,
        (cs % 6000) / 100,
        cs % 100
    )
}

fn elrc_stamp(t: f64) -> String {
    let cs = (t.max(0.0) * 100.0).round() as u64;
    format!(
        "<{:02}:{:02}.{:02}>",
        cs / 6000,
        (cs % 6000) / 100,
        cs % 100
    )
}

fn srt_stamp(t: f64) -> String {
    let ms = (t.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02},{:03}",
        ms / 3_600_000,
        (ms % 3_600_000) / 60_000,
        (ms % 60_000) / 1000,
        ms % 1000
    )
}

fn ass_stamp(t: f64) -> String {
    let cs = (t.max(0.0) * 100.0).round() as u64;
    format!(
        "{}:{:02}:{:02}.{:02}",
        cs / 360_000,
        (cs % 360_000) / 6000,
        (cs % 6000) / 100,
        cs % 100
    )
}

fn lrc_header(args: &Args) -> String {
    let mut h = String::new();
    if let Some(t) = &args.title {
        h.push_str(&format!("[ti:{}]\n", t.replace('\n', " ")));
    }
    if let Some(a) = &args.artist {
        h.push_str(&format!("[ar:{}]\n", a.replace('\n', " ")));
    }
    if let Some(a) = &args.album {
        h.push_str(&format!("[al:{}]\n", a.replace('\n', " ")));
    }
    if !h.is_empty() {
        h.push_str("[by:tinyasr-mn]\n");
    }
    h
}

fn format_lrc(lines: &[Line], offset: f64, args: &Args) -> String {
    let mut out = lrc_header(args);
    for l in lines {
        out.push_str(&lrc_stamp(shift(l.start(), offset)));
        out.push_str(&l.text());
        out.push('\n');
    }
    out
}

/// Enhanced LRC (A2 extension): `[mm:ss.xx] <mm:ss.xx>word <mm:ss.xx>word ...` — each tag marks the start of the
/// following word, which is what karaoke-style LRC players use to highlight/sweep the line.
fn format_elrc(lines: &[Line], offset: f64, args: &Args) -> String {
    let mut out = lrc_header(args);
    for l in lines {
        out.push_str(&lrc_stamp(shift(l.start(), offset)));
        for (i, w) in l.words.iter().enumerate() {
            out.push_str(&elrc_stamp(shift(w.start as f64, offset)));
            out.push_str(&w.text);
            let next_joined = l.words.get(i + 1).is_some_and(|n| n.join);
            if i + 1 < l.words.len() && !next_joined {
                out.push(' ');
            }
        }
        out.push('\n');
    }
    out
}

/// Display end of a line: its last word's end plus a short hold, never overlapping the next line.
fn display_end(lines: &[Line], i: usize, offset: f64) -> f64 {
    const HOLD: f64 = 0.35;
    let l = &lines[i];
    let start = shift(l.start(), offset);
    let mut end = (shift(l.end(), offset) + HOLD).max(start + 0.35);
    if let Some(next) = lines.get(i + 1) {
        let next_start = shift(next.start(), offset);
        if next_start > start && end > next_start {
            end = next_start;
        }
    }
    end
}

fn format_srt(lines: &[Line], offset: f64) -> String {
    let mut out = String::new();
    for (i, l) in lines.iter().enumerate() {
        let start = shift(l.start(), offset);
        let end = display_end(lines, i, offset);
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            srt_stamp(start),
            srt_stamp(end),
            l.text()
        ));
    }
    out
}

fn ass_escape(text: &str) -> String {
    let mut s = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '{' | '}' => s.push('\u{FFFD}'),
            '\\' => s.push('/'),
            '\n' | '\r' => s.push(' '),
            c => s.push(c),
        }
    }
    s
}

/// ASS karaoke: one Dialogue per line; each word is preceded by {\kf<centiseconds>} so players sweep the fill
/// across the word (VLC, mpv, PotPlayer, Aegisub).
fn format_ass(lines: &[Line], offset: f64) -> String {
    let mut out = String::from(
        "[Script Info]\n\
         ScriptType: v4.00+\n\
         PlayResX: 1920\n\
         PlayResY: 1080\n\
         WrapStyle: 0\n\
         ScaledBorderAndShadow: yes\n\
         \n\
         [V4+ Styles]\n\
         Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: Default,Arial,80,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,1,2,60,60,80,1\n\
         \n\
         [Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
    );
    for (i, l) in lines.iter().enumerate() {
        let start = shift(l.start(), offset);
        let end = display_end(lines, i, offset);
        let mut text = String::new();
        for (j, w) in l.words.iter().enumerate() {
            let w_start = shift(w.start as f64, offset);
            let w_next = l
                .words
                .get(j + 1)
                .map(|n| shift(n.start as f64, offset))
                .unwrap_or(end)
                .min(end)
                .max(w_start);
            let cs = ((w_next - w_start) * 100.0).round().max(1.0) as u64;
            if j > 0 && !w.join {
                text.push(' ');
            }
            text.push_str(&format!("{{\\kf{cs}}}{}", ass_escape(&w.text)));
        }
        out.push_str(&format!(
            "Dialogue: 0,{},{},Default,,0,0,0,,{}\n",
            ass_stamp(start),
            ass_stamp(end),
            text
        ));
    }
    out
}

fn format_txt(lines: &[Line]) -> String {
    let mut out = String::new();
    for l in lines {
        out.push_str(&l.text());
        out.push('\n');
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_json(lines: &[Line], offset: f64, args: &Args, duration: f64) -> String {
    let file_name = args
        .input
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("  \"file\": {},\n", json_escape(&file_name)));
    out.push_str(&format!("  \"lang\": {},\n", json_escape(&args.lang)));
    out.push_str(&format!("  \"duration\": {:.2},\n", duration));
    out.push_str("  \"lines\": [\n");
    for (i, l) in lines.iter().enumerate() {
        out.push_str("    {\n");
        out.push_str(&format!(
            "      \"start\": {:.2},\n",
            shift(l.start(), offset)
        ));
        out.push_str(&format!("      \"end\": {:.2},\n", shift(l.end(), offset)));
        out.push_str(&format!("      \"text\": {},\n", json_escape(&l.text())));
        out.push_str("      \"words\": [\n");
        for (j, w) in l.words.iter().enumerate() {
            out.push_str(&format!(
                "        {{\"text\": {}, \"start\": {:.2}, \"end\": {:.2}, \"join\": {}}}",
                json_escape(&w.text),
                shift(w.start as f64, offset),
                shift(w.end as f64, offset),
                w.join
            ));
            out.push_str(if j + 1 < l.words.len() { ",\n" } else { "\n" });
        }
        out.push_str("      ]\n");
        out.push_str(if i + 1 < lines.len() {
            "    },\n"
        } else {
            "    }\n"
        });
    }
    out.push_str("  ]\n}\n");
    out
}

fn render(format: Format, lines: &[Line], args: &Args, duration: f64) -> String {
    match format {
        Format::Lrc => format_lrc(lines, args.offset, args),
        Format::Elrc => format_elrc(lines, args.offset, args),
        Format::Srt => format_srt(lines, args.offset),
        Format::Ass => format_ass(lines, args.offset),
        Format::Json => format_json(lines, args.offset, args, duration),
        Format::Txt => format_txt(lines),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------------------------------------------

fn run() -> Result<(), String> {
    let mut args = parse_args()?;
    if !args.input.is_file() {
        return Err(format!("input file not found: {}", args.input.display()));
    }

    let outputs = output::plan(&args)?;
    let model_dir = find_model_dir(&args)?;
    let vad_path = args
        .vad
        .clone()
        .unwrap_or_else(|| model_dir.join("silero_vad.onnx"));
    if !vad_path.is_file() {
        return Err(format!(
            "VAD model not found: {}\n  put silero_vad.onnx in the model directory, or pass --vad <path>",
            vad_path.display()
        ));
    }

    // spoken language detection when --lang auto
    if args.lang.eq_ignore_ascii_case("auto") {
        let (lang, confidence) = detect_language(&args, &model_dir, &vad_path)?;
        if !args.quiet {
            eprintln!("detected language: {lang} (p={confidence:.2})");
        }
        args.lang = lang;
    }

    let asr_path = args
        .model
        .clone()
        .unwrap_or_else(|| model_dir.join(format!("{}.tzf", args.lang)));
    if !asr_path.is_file() {
        return Err(format!(
            "recognizer model not found: {}\n  put {}.tzf in the model directory, or pass --model <path> / --model-dir <dir>",
            asr_path.display(),
            args.lang
        ));
    }

    // optional paragraph / line-break model
    let para_path: Option<PathBuf> = if args.no_para {
        None
    } else if let Some(p) = &args.para {
        Some(p.clone())
    } else {
        let p = model_dir.join("tinypar.tpar");
        p.is_file().then_some(p)
    };

    let mut models = Models::load_file(&asr_path, &vad_path)
        .map_err(|e| format!("failed to load model: {e}"))?;
    if let Some(p) = &para_path {
        models
            .set_para_file(Some(p))
            .map_err(|e| format!("failed to load paragraph model {}: {e}", p.display()))?;
    }
    models.set_threads(args.threads);

    // hotwords / context
    let mut hotwords = args.hotwords.clone();
    if let Some(f) = &args.hotwords_file {
        let text = fs::read_to_string(f)
            .map_err(|e| format!("cannot read hotwords file {}: {e}", f.display()))?;
        for line in text.lines() {
            let line = line.trim();
            if !line.is_empty() && !line.starts_with('#') {
                hotwords.push(line.to_string());
            }
        }
    }
    let mut context = args.context.clone().unwrap_or_default();
    if let Some(f) = &args.context_file {
        let text = fs::read_to_string(f)
            .map_err(|e| format!("cannot read context file {}: {e}", f.display()))?;
        if !context.is_empty() {
            context.push('\n');
        }
        context.push_str(&text);
    }

    let started = Instant::now();
    let rec = recognize(&args, &models, &hotwords, &context)?;
    let elapsed = started.elapsed().as_secs_f64();

    if rec.words.is_empty() {
        return Err(
            "no speech was recognized in this audio (silence, music only, or wrong model?)".into(),
        );
    }

    let has_para = para_path.is_some();
    let lines = build_lines(&rec.words, has_para, args.max_line, args.gap);
    if lines.is_empty() {
        return Err("no lyric lines were produced from the recognized words".into());
    }
    let word_count: usize = lines.iter().map(|l| l.words.len()).sum();

    let written = output::write_all(&args, outputs, &lines, rec.duration)?;
    let to_stdout = args.out.as_deref() == Some("-");

    if !args.quiet {
        let speed = if elapsed > 0.0 {
            rec.duration / elapsed
        } else {
            0.0
        };
        if !to_stdout {
            for p in &written {
                eprintln!("wrote {}", p.display());
            }
        }
        eprintln!(
            "{} lines, {} words · {:.1}s audio in {:.2}s ({:.0}× realtime) · lang={}{}",
            lines.len(),
            word_count,
            rec.duration,
            elapsed,
            speed,
            args.lang,
            if has_para {
                ""
            } else {
                " · no paragraph model"
            }
        );
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
