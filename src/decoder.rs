//! Both the streaming recognizer and language detector consume 16 kHz mono f32le.
use super::{Args, find_ffmpeg};
use std::{
    fs::File,
    io::{BufReader, Read},
    process::{Command, Stdio},
    thread,
};

fn diagnostics(mut stream: impl Read) -> String {
    const LIMIT: usize = 8192;
    let mut tail = Vec::with_capacity(LIMIT * 2);
    let mut chunk = [0; LIMIT];
    while let Ok(n) = stream.read(&mut chunk) {
        if n == 0 {
            break;
        }
        tail.extend_from_slice(&chunk[..n]);
        tail.drain(..tail.len().saturating_sub(LIMIT));
    }
    String::from_utf8_lossy(&tail).trim().to_owned()
}

// The consumer returns true when it has enough speech to stop decoding early.
pub fn read(
    args: &Args,
    consume: impl FnOnce(&mut dyn Read) -> Result<bool, String>,
) -> Result<(), String> {
    if args.pcm {
        let file = File::open(&args.input).map_err(|e| format!("cannot open PCM: {e}"))?;
        consume(&mut BufReader::new(file))?;
        return Ok(());
    }
    let mut child = Command::new(find_ffmpeg())
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-i"])
        .arg(&args.input)
        .args([
            "-map",
            &format!("0:a:{}", args.track),
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            "1",
            "-af",
            "aresample=16000:async=1:first_pts=0",
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to start ffmpeg: {e}"))?;
    let stderr = child.stderr.take().unwrap();
    let drain = thread::spawn(move || diagnostics(stderr));
    let result = consume(&mut child.stdout.take().unwrap());
    if !matches!(result, Ok(false)) {
        let _ = child.kill();
    }
    let status = child
        .wait()
        .map_err(|e| format!("waiting for ffmpeg failed: {e}"))?;
    let detail = drain.join().map_err(|_| "cannot read ffmpeg diagnostics")?;
    if !result? && !status.success() {
        return Err(format!(
            "ffmpeg could not decode '{}' ({status}): {detail}",
            args.input.display()
        ));
    }
    Ok(())
}

pub fn speech(args: &Args, lid: &tinyasr::lid::Model) -> Result<Vec<f32>, String> {
    const LIMIT: usize = 30 * 16000;
    let mut speech = Vec::with_capacity(LIMIT);
    read(args, |input| {
        let mut bytes = Vec::new();
        loop {
            bytes.clear();
            // Continue through long quiet introductions without retaining all the PCM.
            input
                .take(60 * 16000 * 4)
                .read_to_end(&mut bytes)
                .map_err(|e| e.to_string())?;
            if bytes.is_empty() {
                return Ok(false);
            }
            let pcm: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            for (start, end) in lid.speech_ranges(&pcm).ok_or("VAD is unavailable")? {
                speech.extend_from_slice(&pcm[start..end.min(start + LIMIT - speech.len())]);
                if speech.len() == LIMIT {
                    return Ok(true);
                }
            }
        }
    })?;
    Ok(speech)
}

#[cfg(test)]
mod tests {
    #[test]
    fn diagnostic_tail_is_bounded() {
        let input = format!("{}END", "x".repeat(1_000_000));
        let tail = super::diagnostics(input.as_bytes());
        assert_eq!(tail.len(), 8192);
        assert!(tail.ends_with("END"));
    }
}
