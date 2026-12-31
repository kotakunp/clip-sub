"""Benchmark a private recording locally with an optional independently annotated reference."""
import argparse
import collections
import contextlib
import functools
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from .score import normalize
else:
    from score import normalize


def distance(a, b):
    """Levenshtein distance using two rows, including for character error."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
    return row[-1]


def compare(reference, result):
    """Score short samples. Match anonymous labels by maximizing paired turn counts."""
    truth, predicted = reference["turns"], result["turns"]
    ref, hyp = [normalize(" ".join(t["text"] for t in turns)) for turns in (truth, predicted)]
    if not ref:
        raise ValueError("Expected a nonempty reference")
    ref_chars, hyp_chars = ref.replace(" ", ""), hyp.replace(" ", "")
    report = {"wer": distance(ref.split(), hyp.split()) / len(ref.split()),
              "cer": distance(ref_chars, hyp_chars) / len(ref_chars)}
    # Greedy, one-to-one positive overlaps. Unmatched reference turns count as misses.
    candidates = sorted((min(r["end"], p["end"]) - max(r["start"], p["start"]), i, j)
                        for i, r in enumerate(truth) for j, p in enumerate(predicted))
    pairs, taken = {}, set()
    for overlap, i, j in reversed(candidates):
        if overlap > 0 and i not in pairs and j not in taken:
            pairs[i] = j
            taken.add(j)
    errors = [abs(truth[i]["start"] - predicted[j]["start"]) for i, j in pairs.items()]
    report["matched_turns"] = len(pairs)
    report["reference_turns"] = len(truth)
    report["mean_onset_error_seconds"] = statistics.mean(errors) if errors else None
    counts = collections.defaultdict(collections.Counter)
    for i, j in pairs.items():
        a, b = truth[i].get("speaker"), predicted[j].get("speaker")
        if a is not None and b is not None:
            counts[a][b] += 1
    labels = list(counts)
    if len(labels) > 10 or len({k for row in counts.values() for k in row}) > 10:
        raise ValueError("Use short evaluation clips with at most ten speakers")

    @functools.lru_cache(None)
    def best(i, used):
        if i == len(labels):
            return 0
        scores = [best(i+1, used)]
        for label, matches in counts[labels[i]].items():
            if label not in used:
                scores.append(matches + best(i+1, used | {label}))
        return max(scores)

    labeled = sum(t.get("speaker") is not None for t in truth)
    report["speaker_turn_accuracy"] = best(0, frozenset()) / labeled if labeled else None
    return report


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from webapp import server
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path, nargs="?", default=server.DEMO)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--lang", default="auto", choices=("auto", "mn", "en"))
    parser.add_argument("--track", type=int, default=0)
    args = parser.parse_args()
    media = args.media.resolve()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(sys.stderr):
        start = time.perf_counter()
        server.create_job("eval", media.name, media.suffix.lower(), Path(tmp), media,
                          lang=args.lang, track=args.track)
        server.process_job("eval")
        elapsed = time.perf_counter() - start
        job = server.snapshot_job("eval")
        if job["status"] != "done":
            parser.error(job["error"])
        result = job["result"]
    report = {key: result[key] for key in ("lang", "duration", "words", "warnings")}
    report.update(seconds=round(elapsed, 3), turns=len(result["turns"]), speakers=len(result["speakers"]))
    try:
        import resource
    except ImportError:
        pass
    else:
        scale = 1024**2 if sys.platform == "darwin" else 1024
        report["worker_peak_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 1)
        report["largest_child_peak_mib"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / scale, 1)
    if args.reference:
        report.update(compare(json.loads(args.reference.read_text(encoding="utf-8")), result))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
