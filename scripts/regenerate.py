"""Rebuild every table and figure from the saved samples and the judge cache.

    python scripts/regenerate.py                 # everything, in order; stops at the first failure
    python scripts/regenerate.py --list          # show the steps
    python scripts/regenerate.py --from summary  # start at a step (name from --list)
    python scripts/regenerate.py --fill-judge    # let steps send names the judge has not rated

When to run it: after `python scripts/human_tasks.py analyze --fill-judge --freeze` has
written the judge's cut into scorer_config.json. Every number in results/ was computed with
a provisional cut of 3.0; this recomputes all of them at the frozen cut.

It needs no model weights for the tables: rows are re-scored from results/samples/. A
different cut does not change which 200 names per checkpoint the judge was asked about, so
the re-scoring makes no API calls. The two baseline scripts sample again and, once the scorer
is in judge mode, need ratings for a few thousand names they have not sent before: pass
--fill-judge (about 9,000 calls, under $2).

One step needs local files that are not in git: "measures" reads which names each
post-training run trained on (checkpoints/post_rounds_*/used.csv.gz). It is skipped with a
note if they are missing, and results/recovery_measures.csv keeps its old values.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
JUDGE = "{fill}"          # replaced by --fill-judge or dropped


def steps() -> list[tuple[str, list[str], str]]:
    """(name, command, what it writes)"""
    rescore = lambda table: [PY, "scripts/eval_checkpoint.py", "--rescore", table, JUDGE]  # noqa: E731
    return [
        ("grids", rescore("results/checkpoints.csv"), "results/checkpoints.csv"),
        ("reference", rescore("results/reference/checkpoints.csv"), "results/reference/checkpoints.csv"),
        ("decoding", rescore("results/decoding.csv"), "results/decoding.csv"),
        ("post-training", rescore("results/recovery.csv"), "results/recovery.csv"),
        ("big", rescore("results/recovery_big.csv"), "results/recovery_big.csv"),
        ("summary", [PY, "scripts/summarize_runs.py"], "results/summary.md"),
        ("figures", [PY, "scripts/make_figures.py"], "results/figures/"),
        ("reference-figures", [PY, "scripts/make_figures.py", "results/reference/checkpoints.csv"], "results/reference/figures/"),
        ("sensitivity-lstm", [PY, "scripts/sensitivity.py", "lstm"], "results/sensitivity.md"),
        ("sensitivity-transformer", [PY, "scripts/sensitivity.py", "transformer"], "results/sensitivity_transformer.md"),
        ("dial", [PY, "scripts/originality_dial.py"], "results/originality.md"),
        ("measures", [PY, "experiments/recovery.py", "measures"], "results/recovery_measures.csv"),
        ("recovery", [PY, "scripts/summarize_recovery.py"], "results/recovery.md"),
        ("sanity", [PY, "scripts/sanity_check.py", JUDGE], "outputs/sanity_check.csv"),
        ("bigram", [PY, "scripts/run_bigram_baseline.py", JUDGE], "outputs/baseline/"),
        ("round2", [PY, "scripts/round2.py", "analyze"], "results/round2.md"),
        ("errors", [PY, "scripts/error_sheet.py", "analyze"], "results/error_analysis.md"),
    ]


def skip_reason(name: str) -> str | None:
    """Why a step cannot run yet, or None."""
    if name == "measures" and not list((ROOT / "checkpoints").glob("post_rounds_*/used.csv.gz")):
        return "the post-training runs' own files are not on this machine (checkpoints/post_rounds_*/used.csv.gz)"
    if name == "round2" and not list((ROOT / "outputs" / "human_study").glob("rater_*_round2.csv")):
        return "nobody has rated the second round yet"
    if name == "errors":
        import csv
        with open(ROOT / "outputs" / "error_analysis" / "sheet.csv", newline="", encoding="utf-8") as f:
            if any(not row["label"].strip() for row in csv.DictReader(f)):
                return "the error-analysis sheet is not fully labeled yet"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from", dest="start", metavar="STEP")
    ap.add_argument("--only", nargs="+", metavar="STEP")
    ap.add_argument("--fill-judge", action="store_true")
    args = ap.parse_args()
    todo = steps()
    names = [n for n, _, _ in todo]
    if args.list:
        for n, cmd, out in todo:
            print(f"{n:24} {' '.join(c for c in cmd[1:] if c != JUDGE):62} -> {out}")
        return
    for wanted in ([args.start] if args.start else []) + (args.only or []):
        if wanted not in names:
            sys.exit(f"no step called {wanted!r}; steps are: {', '.join(names)}")
    if args.start:
        todo = todo[names.index(args.start):]
    if args.only:
        todo = [t for t in todo if t[0] in args.only]
    skipped = []
    for n, cmd, out in todo:
        why = skip_reason(n)
        if why:
            print(f"== {n}: skipped, {why}", flush=True)
            skipped.append(n)
            continue
        cmd = [c for c in (("--fill-judge" if args.fill_judge else None) if c == JUDGE else c for c in cmd) if c]
        print(f"== {n}: {' '.join(cmd[1:])}", flush=True)
        done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if done.returncode != 0:
            print(done.stdout[-2000:])
            print(done.stderr[-3000:])
            sys.exit(f"step {n!r} failed; fix it and continue with --from {n}")
        last = [x for x in done.stdout.strip().splitlines() if x.strip()]
        print(f"   ok -> {out}" + (f"   ({last[-1][:100]})" if last and n in ("grids", "reference", "decoding", "post-training", "big") else ""),
              flush=True)
    print("done" + (f"; skipped: {', '.join(skipped)}" if skipped else ""))


if __name__ == "__main__":
    main()
