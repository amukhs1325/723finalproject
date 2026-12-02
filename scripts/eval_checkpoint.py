"""Score checkpoints: sample names, score them, write one row per checkpoint.

    python scripts/eval_checkpoint.py checkpoints/lstm_medium_s0/            # every step*.pt in a run
    python scripts/eval_checkpoint.py checkpoints/bigram.json                # or single files
    python scripts/eval_checkpoint.py <run dir> --fill-judge                 # also judge new names
    python scripts/eval_checkpoint.py --rescore results/checkpoints.csv      # score a table again from saved samples

Each checkpoint: 1,000 names at temperature 1, top-p 1, seed 0 (override with flags for
the decoding sweep). Rows go to results/checkpoints.csv, keyed by checkpoint and sampling
settings, so rerunning replaces a row instead of duplicating it. Samples are saved under
results/samples/ for error analysis.

Any checkpoint that cvl.sampling.load_checkpoint can open works. Validation loss is read
from the model if it carries one (`model.meta["val_loss"]`, nats per symbol with the end
marker counted), or computed for n-gram models.

Judge ratings: scoring never calls the API by itself. Names the judge has not seen are
listed, and --fill-judge sends them (needs OPENAI_API_KEY).

How many names the judge sees per checkpoint is --judge-sample (default 200). The student
model (student.pt) scores every novel name for free, the judge rates a random 200, and the
two are combined into an unbiased estimate with a standard error (cvl/estimate.py). Use
--judge-sample all to judge every novel name instead. Columns written:
    creativity_rate_judge   the judge-based creativity rate (estimate, or exact with "all")
    creativity_rate_se      its standard error (0 when exact)
    creativity_rate_student the student alone, uncorrected. Biased; shown for comparison only.
    creativity_rate_ngram   the 3-gram version, as before
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvl.data import ROOT, load_split  # noqa: E402
from cvl.sampling import load_checkpoint, sample  # noqa: E402
from cvl.estimate import PROVISIONAL_CUT, plausible_share  # noqa: E402
from cvl.scorer import default_scorer  # noqa: E402
from cvl.student import STUDENT_PATH, Student  # noqa: E402

RESULTS = ROOT / "results" / "checkpoints.csv"
KEY = ["checkpoint", "n", "temperature", "top_p", "seed"]


def find_checkpoints(paths: list[str]) -> list[Path]:
    found = []
    for p in map(Path, paths):
        if p.is_dir():
            files = [f for f in p.iterdir() if f.suffix in (".pt", ".json")]
            found += sorted(files, key=lambda f: (step_of(f) if step_of(f) is not None else -1, f.name))
        else:
            found.append(p)
    return found


def step_of(path: Path) -> int | None:
    m = re.search(r"step(\d+)", path.stem)
    return int(m.group(1)) if m else None


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def sample_file(sample_dir: Path, run: str, ck: Path, temperature: float, top_p: float, seed: int, n: int) -> Path:
    size = "" if n == 1000 else f"_n{n}"          # the standard 1,000-name files keep their old names
    return sample_dir / run / f"{ck.stem}_t{temperature:g}_p{top_p:g}_s{seed}{size}.txt"


def score_batches(name_lists: list[list[str]], scorer=None, fill_judge: bool = False,
                  judge_sample: str | int = "200", quiet: bool = False) -> list[dict | None]:
    """Score lists of samples the way every table in results/ is scored. One dict per list.

    The dict is Scorer.score plus the judge-based estimate (student on every novel name, judge
    on a random sample of them). Before the scorer freezes, creativity_rate is the 3-gram
    version and the estimate sits beside it. After the freeze (judge mode) creativity_rate IS
    the estimate, and a list whose sampled names the judge has not all rated gives None.
    """
    from cvl.scorer import clean_sample
    scorer = scorer or default_scorer()
    m = None if judge_sample == "all" else int(judge_sample)
    student = Student.load() if STUDENT_PATH.exists() else None
    cut = scorer.judge_cut if scorer.judge_cut is not None else PROVISIONAL_CUT
    info = []
    for names in name_lists:
        tab = scorer.table([clean_sample(x) for x in names], strict=False)
        novel = tab[tab["novel"] & tab["gate_ok"] & tab["first_occurrence"]]["name"].tolist()
        info.append({"names": names, "novel": novel})
    for b in info:
        b["share"] = plausible_share(b["novel"], scorer.judge, student, cut, m)
    unseen = list(dict.fromkeys(x for b in info for x in b["share"]["missing"]))
    if unseen and fill_judge:
        scorer.judge.fill(unseen, verbose=not quiet)
        for b in info:
            b["share"] = plausible_share(b["novel"], scorer.judge, student, cut, m)
    elif unseen:
        print(f"{len(unseen)} names need a judge rating; pass --fill-judge to send them")
    out = []
    for b in info:
        sh, n = b["share"], len(b["names"])
        if scorer.plausibility_mode == "judge" and sh["missing"]:
            out.append(None)
            continue
        r = scorer.score(b["names"], strict=False)
        scale = sh["n"] / n                      # unique novel gate-passing names per sample
        r.update({                                # rounded: the student's sums differ in the 11th decimal from run to run
            "creativity_rate_judge": None if sh["estimate"] is None else round(sh["estimate"] * scale, 10),
            "creativity_rate_se": None if sh["se"] is None else round(sh["se"] * scale, 10),
            "creativity_rate_student": round(sh["student_only"] * scale, 10),
            "judged_names": sh["judged"], "judge_method": sh["method"], "judge_cut_used": cut,
        })
        if scorer.plausibility_mode == "judge":
            r["creativity_rate"], r["plausible_rate_given_novel"] = r["creativity_rate_judge"], sh["estimate"]
        out.append(r)
    return out


def evaluate(jobs: list[dict], out: Path = RESULTS, fill_judge: bool = False, judge_sample: str | int = "200",
             scorer=None, quiet: bool = False) -> pd.DataFrame:
    """Sample, score and record a list of jobs; returns the new rows.

    A job is {"ck": checkpoint path} plus optional "n" (1000), "temperature" (1.0), "top_p" (1.0),
    "seed" (0), "run" (the checkpoint's folder name) and "extra" (more columns for its row).
    One call judges all its unseen names together, so use one call per batch of work and never
    two processes at once: each would overwrite the other's additions to judge_cache.csv.
    """
    val = load_split("val")
    sample_dir = out.parent / "samples"
    batches, loaded = [], {}
    for job in jobs:                             # sample everything first (no API calls)
        ck = Path(job["ck"])
        n, temp, top_p, seed = job.get("n", 1000), job.get("temperature", 1.0), job.get("top_p", 1.0), job.get("seed", 0)
        model = loaded[ck] if ck in loaded else loaded.setdefault(ck, load_checkpoint(ck))
        names = sample(model, n=n, temperature=temp, top_p=top_p, seed=seed)
        meta = getattr(model, "meta", {}) or {}
        val_loss = meta.get("val_loss")
        if val_loss is None and hasattr(model, "val_loss"):
            val_loss = model.val_loss(val)
        run = job.get("run") or (ck.parent.name if step_of(ck) is not None else ck.stem)
        path = sample_file(sample_dir, run, ck, temp, top_p, seed, n)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(names) + "\n", encoding="utf-8")
        batches.append(dict(ck=ck, run=run, names=names, val_loss=val_loss, params=meta.get("params"),
                            step=meta.get("step", step_of(ck)), temperature=temp, top_p=top_p, seed=seed,
                            extra=job.get("extra", {})))
        if not quiet:
            print(f"sampled {rel(ck)} t={temp:g} p={top_p:g} n={n}", flush=True)
    scores = score_batches([b["names"] for b in batches], scorer, fill_judge, judge_sample, quiet)
    rows = [{"run": b["run"], "checkpoint": rel(b["ck"]), "step": b["step"], "val_loss": b["val_loss"],
             "params": b["params"], "temperature": b["temperature"], "top_p": b["top_p"], "seed": b["seed"],
             **r, **b["extra"]} for b, r in zip(batches, scores) if r is not None]
    new = pd.DataFrame(rows)
    if len(new) and out.exists():
        old = pd.read_csv(out)
        merged = old.merge(new[KEY].drop_duplicates(), on=KEY, how="left", indicator=True)
        new = pd.concat([old[(merged["_merge"] == "left_only").to_numpy()], new], ignore_index=True)
    if len(new):
        out.parent.mkdir(parents=True, exist_ok=True)
        new.sort_values(["run", "step", "temperature", "top_p", "seed"], na_position="first").to_csv(out, index=False)
    return pd.DataFrame(rows)


def rescore(table: Path, fill_judge: bool = False, judge_sample: str | int = "200", scorer=None,
            quiet: bool = False) -> pd.DataFrame:
    """Score every row of a results table again from its saved sample file. No model is loaded and
    nothing is sampled, so this works without the weights and costs nothing unless the judge sample
    of some row has changed. Used after the scorer freezes (scripts/regenerate.py)."""
    table = Path(table)
    old = pd.read_csv(table)
    sample_dir = table.parent / "samples"
    lists, at = [], []
    for i, r in enumerate(old.itertuples()):
        path = sample_file(sample_dir, r.run, Path(r.checkpoint), r.temperature, r.top_p, int(r.seed), int(r.n))
        if path.exists():
            lists.append(path.read_text(encoding="utf-8").split("\n")[:-1])
            at.append(i)
        elif not quiet:
            print(f"no saved samples for {r.checkpoint} (t={r.temperature:g}, p={r.top_p:g}); row left as it is")
    rows = old.to_dict("records")
    done = 0
    for i, r in zip(at, score_batches(lists, scorer, fill_judge, judge_sample, quiet)):
        if r is not None:
            rows[i].update(r)
            done += 1
    new = pd.DataFrame(rows)
    new = new[list(old.columns) + [c for c in new.columns if c not in old.columns]]
    new.to_csv(table, index=False)
    if not quiet:
        print(f"re-scored {done} of {len(old)} rows of {rel(table)}")
    return new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="checkpoint files or run directories")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--fill-judge", action="store_true", help="send unseen names to the judge")
    ap.add_argument("--judge-sample", default="200",
                    help="novel names per checkpoint to judge: a number, or 'all' (default 200)")
    ap.add_argument("--rescore", type=Path, metavar="TABLE",
                    help="score every row of a results table again from its saved samples (no weights needed)")
    args = ap.parse_args()
    if args.rescore:
        rescore(args.rescore, fill_judge=args.fill_judge, judge_sample=args.judge_sample)
        return
    ckpts = find_checkpoints(args.paths)
    if not ckpts:
        sys.exit("no checkpoints found")
    jobs = [{"ck": ck, "n": args.n, "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed}
            for ck in ckpts]
    rows = evaluate(jobs, out=args.out, fill_judge=args.fill_judge, judge_sample=args.judge_sample)
    show = ["run", "step", "val_loss", "creativity_rate_judge", "creativity_rate_se", "creativity_rate_student",
            "creativity_rate_ngram", "novel_rate", "copy_rate", "judged_names"]
    print()
    print(rows[show].round(3).to_string(index=False))
    print(f"\nwrote {len(rows)} rows to {rel(args.out)}")


if __name__ == "__main__":
    main()
