use std::{fs, process::Command};

#[test]
fn rejects_all_collisions_before_decoding() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("test.mp4");
    let edited = dir.path().join("test.srt");
    fs::write(&src, b"source").unwrap();
    fs::write(&edited, b"captions").unwrap();
    for options in [vec!["-f", "txt,srt"], vec!["-o", "test.mp4", "--force"]] {
        let output = Command::new(env!("CARGO_BIN_EXE_tinyasr-mn"))
            .current_dir(dir.path())
            .arg("test.mp4")
            .args(options)
            .output()
            .unwrap();
        assert!(!output.status.success());
        let err = String::from_utf8(output.stderr).unwrap();
        assert!(
            err.contains("already exists") || err.contains("refusing"),
            "{err}"
        );
    }
    assert_eq!(fs::read(src).unwrap(), b"source");
    assert_eq!(fs::read(edited).unwrap(), b"captions");
    assert!(!dir.path().join("test.txt").exists());
}

#[test]
fn invalid_options_fail_before_reading_input() {
    for options in [
        vec!["--offset", "inf"],
        vec!["--gap", "NaN"],
        vec!["--context", "text", "--hotword", "word"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_tinyasr-mn"))
            .arg("missing.wav")
            .args(options)
            .output()
            .unwrap();
        assert!(!output.status.success());
        let err = String::from_utf8(output.stderr).unwrap();
        assert!(
            err.contains("finite") || err.contains("either hotwords"),
            "{err}"
        );
    }
}
