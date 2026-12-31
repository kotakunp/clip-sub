//! Validate every destination before decoding. Stage every export before publishing any.
use super::{Args, Format, Line, render};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

type Outputs = Vec<(Format, PathBuf)>;

fn validate(input: &Path, path: &Path, force: bool) -> Result<(), String> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("cannot inspect {}: {e}", path.display())),
    };
    if !meta.is_file()
        || same_file::is_same_file(input, path)
            .map_err(|e| format!("cannot compare {}: {e}", path.display()))?
    {
        return Err(format!(
            "refusing to overwrite input, link or non-file: {}",
            path.display()
        ));
    }
    if !force {
        return Err(format!(
            "{} already exists (use --force to replace)",
            path.display()
        ));
    }
    Ok(())
}

pub(super) fn plan(args: &Args) -> Result<Outputs, String> {
    if args.out.as_deref() == Some("-") {
        return Ok(vec![]);
    }
    let dir = args
        .out_dir
        .as_deref()
        .or_else(|| args.input.parent())
        .unwrap_or(Path::new("."));
    args.formats
        .iter()
        .map(|&fmt| {
            let path = args.out.as_ref().map(PathBuf::from).unwrap_or_else(|| {
                let mut name = args.input.file_stem().unwrap_or_default().to_owned();
                name.push(fmt.suffix());
                dir.join(name)
            });
            validate(&args.input, &path, args.force)?;
            Ok((fmt, path))
        })
        .collect()
}

pub(super) fn write_all(
    args: &Args,
    outputs: Outputs,
    lines: &[Line],
    duration: f64,
) -> Result<Vec<PathBuf>, String> {
    if outputs.is_empty() {
        print!("{}", render(args.formats[0], lines, args, duration));
        return Ok(vec![]);
    }
    let mut staged = Vec::new();
    for (fmt, path) in outputs {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let stage = || -> std::io::Result<NamedTempFile> {
            fs::create_dir_all(dir)?;
            let mut tmp = NamedTempFile::new_in(dir)?;
            tmp.write_all(render(fmt, lines, args, duration).as_bytes())?;
            tmp.as_file().sync_all()?;
            Ok(tmp)
        };
        staged.push((
            stage().map_err(|e| format!("cannot stage {}: {e}", path.display()))?,
            path,
        ));
    }
    for (_, path) in &staged {
        validate(&args.input, path, args.force)?;
    }
    staged
        .into_iter()
        .map(|(tmp, path)| {
            let result = if args.force {
                tmp.persist(&path)
            } else {
                tmp.persist_noclobber(&path)
            };
            result.map_err(|e| format!("cannot publish {}: {e}", path.display()))?;
            Ok(path)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn force_never_replaces_source_or_alias() {
        let d = tempfile::tempdir().unwrap();
        let src = d.path().join("clip.mp4");
        fs::write(&src, b"media").unwrap();
        let alias = d.path().join("alias");
        fs::hard_link(&src, &alias).unwrap();
        for p in [&src, &alias] {
            assert!(validate(&src, p, true).is_err());
        }
        #[cfg(unix)]
        {
            let link = d.path().join("link");
            std::os::unix::fs::symlink(&src, &link).unwrap();
            assert!(validate(&src, &link, true).is_err());
        }
        let out = d.path().join("clip.srt");
        fs::write(&out, b"edits").unwrap();
        assert!(validate(&src, &out, false).is_err());
        assert!(validate(&src, &out, true).is_ok());
    }
}
