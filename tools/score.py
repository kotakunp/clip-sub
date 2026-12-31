#!/usr/bin/env python3
"""Score tinyasr-mn transcription accuracy against reference lyrics.

Usage:
    python tools/score.py <reference.txt> <hypothesis.(txt|lrc|lrc.karaoke|lrc|srt|json)> [--max-errors 40]

Both files are normalized before comparison (Unicode NFC, lowercase, punctuation and extra whitespace
removed). Prints word error rate (WER) and character error rate (CER) with a list of word edits.

Reference file: save the official lyrics as UTF-8 plain text (one line per lyric line or one paragraph).
Hypothesis: the .txt, .lrc (plain or enhanced), .srt or .json output written by tinyasr-mn.
"""
import json
import re
import sys
import unicodedata
from pathlib import Path


def extract_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")

    # JSON produced by tinyasr-mn
    if path.suffix.lower() == ".json" or raw.lstrip().startswith("{"):
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and isinstance(data.get("lines"), list):
                return "\n".join(str(l.get("text", "")) for l in data["lines"])
        except json.JSONDecodeError:
            pass

    text = raw.replace("\r\n", "\n").replace("\r", "\n")

    # SRT: drop cue numbers and timing lines, keep the text lines
    if path.suffix.lower() == ".srt" or "-->" in text:
        out = []
        for block in re.split(r"\n\s*\n", text):
            lines = [l.strip() for l in block.splitlines() if l.strip()]
            keep = []
            for l in lines:
                if "-->" in l:
                    continue
                if l.isdigit() and not keep:
                    continue
                keep.append(l)
            if keep:
                out.append("\n".join(keep))
        return "\n".join(out)

    # LRC / enhanced LRC: strip [mm:ss.xx] line stamps, <mm:ss.xx> word tags and metadata tags
    if re.search(r"\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]", text) or re.search(r"^\[(ti|ar|al|by|offset):", text, re.M):
        out = []
        for line in text.splitlines():
            line = re.sub(r"<[^>]*>", "", line)
            line = re.sub(r"\[[^\]]*\]", "", line).strip()
            if line:
                out.append(line)
        return "\n".join(out)

    # plain text
    return text


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    # keep letters, digits and whitespace; everything else becomes a space
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s)
    return " ".join(s.split())


def align(ref: list, hyp: list) -> tuple[int, list[tuple[str, str]]]:
    """Levenshtein edit distance + list of (op, ref_or_hyp_item) edits (op: S, D, I)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        di, dp = d[i], d[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            di[j] = min(dp[j] + 1, di[j - 1] + 1, dp[j - 1] + cost)
    ops: list[tuple[str, tuple[str, str]]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] != hyp[j - 1]:
                ops.append(("S", (ref[i - 1], hyp[j - 1])))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", (ref[i - 1], "")))
            i -= 1
        else:
            ops.append(("I", ("", hyp[j - 1])))
            j -= 1
    ops.reverse()
    return d[n][m], ops


def main() -> int:
    # Windows consoles often default to a legacy code page; make Cyrillic edits printable.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    argv = sys.argv[1:]
    max_errors = 40
    args = []
    i = 0
    while i < len(argv):
        if argv[i] == "--max-errors" and i + 1 < len(argv):
            max_errors = int(argv[i + 1])
            i += 2
        elif argv[i] in ("-h", "--help"):
            print(__doc__)
            return 0
        else:
            args.append(argv[i])
            i += 1
    if len(args) != 2:
        print("usage: python tools/score.py <reference.txt> <hypothesis file> [--max-errors N]", file=sys.stderr)
        return 2

    ref_path, hyp_path = Path(args[0]), Path(args[1])
    for p in (ref_path, hyp_path):
        if not p.is_file():
            print(f"error: file not found: {p}", file=sys.stderr)
            return 1

    ref = normalize(extract_text(ref_path))
    hyp = normalize(extract_text(hyp_path))
    rw, hw = ref.split(), hyp.split()
    if not rw:
        print("error: reference has no words after normalization", file=sys.stderr)
        return 1

    wer_dist, word_ops = align(rw, hw)
    rc, hc = "".join(rw), "".join(hw)
    cer_dist, _ = align(list(rc), list(hc))

    n_s = sum(1 for op, _ in word_ops if op == "S")
    n_d = sum(1 for op, _ in word_ops if op == "D")
    n_i = sum(1 for op, _ in word_ops if op == "I")

    print(f"reference : {len(rw)} words, {len(rc)} chars  ({ref_path})")
    print(f"hypothesis: {len(hw)} words, {len(hc)} chars  ({hyp_path})")
    print()
    print(f"WER: {100.0 * wer_dist / len(rw):6.2f}%   ({wer_dist}/{len(rw)} edits: S={n_s} D={n_d} I={n_i})")
    print(f"CER: {100.0 * cer_dist / len(rc):6.2f}%   ({cer_dist}/{len(rc)} edits, spaces excluded)")
    print()

    if word_ops:
        print("word edits (ref -> hypothesis):")
        for op, (r, h) in word_ops[:max_errors]:
            if op == "S":
                print(f"  sub  '{r}' -> '{h}'")
            elif op == "D":
                print(f"  del  '{r}' (missing from transcript)")
            else:
                print(f"  ins  '{h}' (extra in transcript)")
        if len(word_ops) > max_errors:
            print(f"  ... and {len(word_ops) - max_errors} more edits (use --max-errors N to show more)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
