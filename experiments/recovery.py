"""Post-training from the lowest-loss checkpoints. Design and predictions: docs/recovery_plan.md.

First pass, one round on a fixed set (done 30 November):
    python experiments/recovery.py sets        # 10,000 of each model's own samples, filtered and unfiltered
    python experiments/recovery.py train       # fine-tune both arms -> checkpoints/post_fixed_{arm}_{run}/

Second pass, fresh samples every round: experiments/rounds.py train -> checkpoints/post_rounds_{arm}_{run}/

Scoring, for both passes:
    python experiments/recovery.py score       # every post-trained checkpoint (judge) -> results/recovery.csv
    python experiments/recovery.py big         # 10,000 names from each reported checkpoint -> results/recovery_big.csv
    python experiments/recovery.py measures    # all three versions of creativity, with and without the names a
                                               # run trained on -> results/recovery_measures.csv (no API calls)
    (score takes --only fixed|rounds; score and big take --no-judge)

Arms. fixed_filtered / fixed_unfiltered: the first pass; its reported checkpoint is the one
with the lowest loss on the held-out tenth of its own fine-tuning set. rounds_base,
rounds_atypical, rounds_nosplice, rounds_unfiltered: the second pass; its reported checkpoint
is the last round. Neither rule looks at creativity.

Run `score` and `big` one at a time and never beside another judging script: each process
rewrites judge_cache.csv when it finishes.
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvl.data import ROOT, load_split  # noqa: E402
from cvl.reference_lm import SYMBOLS, encode_batch  # noqa: E402
from cvl.sampling import load_checkpoint, sample  # noqa: E402
from experiments import rounds  # noqa: E402
from experiments.bases import bases  # noqa: E402

FIXED_ARMS = ["filtered", "unfiltered"]
VERSIONS = ["base", "atypical", "nosplice"]
FT_STEPS = [50, 100, 200, 400, 800, 1600, 3200]
PRETRAIN_LR, LR_SCALE, BATCH = rounds.PRETRAIN_LR, rounds.LR_SCALE, rounds.BATCH
TARGET, HOLDOUT_SHARE, MAX_DRAWS, CHUNK = 10_000, 0.1, 200_000, 20_000
POOL_SEED = rounds.POOL_SEED          # evaluation always samples at seed 0
BIG_N, BIG_SEED = 10_000, 1
SET_DIR = ROOT / "results" / "recovery" / "sets"
OUT, OUT_BIG = ROOT / "results" / "recovery.csv", ROOT / "results" / "recovery_big.csv"
OUT_MEASURES = ROOT / "results" / "recovery_measures.csv"


def fixed_run(arm: str, run: str) -> str:
    return f"post_fixed_{arm}_{run}"


# ---- first pass: fine-tuning sets ------------------------------------------------------------
def build_set(model, seed: int, keep, target: int = TARGET, max_draws: int = MAX_DRAWS, chunk: int = CHUNK) -> dict:
    """Sample until `target` distinct names pass `keep` or `max_draws` names have been drawn.

    Returns {"filtered": [...], "unfiltered": [...], "draws": int}: equal-sized lists, each in
    the order the names were drawn. The unfiltered list is the first raw draws, duplicates and all."""
    from cvl.scorer import clean_sample
    raw, kept, i = [], {}, 0
    while len(kept) < target and len(raw) < max_draws:
        names = [clean_sample(x) for x in sample(model, chunk, seed=POOL_SEED + seed + 10 * i)]
        names = [n for n in names if n]
        raw += names
        for n in keep(names):
            kept.setdefault(n, None)
        i += 1
    filtered = list(kept)[:target]
    return {"filtered": filtered, "unfiltered": raw[:len(filtered)], "draws": len(raw), "kept": len(kept)}


def split(names: list[str]) -> tuple[list[str], list[str]]:
    """(train, holdout): the last tenth is held out. Draws are independent, so order is random."""
    h = max(1, int(round(len(names) * HOLDOUT_SHARE)))
    return names[:-h], names[-h:]


def set_path(run: str) -> Path:
    return SET_DIR / f"{run}.csv"


def load_set(run: str, arm: str) -> tuple[list[str], list[str]]:
    d = pd.read_csv(set_path(run), keep_default_na=False)
    d = d[d["arm"] == arm]
    return d[d["split"] == "train"]["name"].tolist(), d[d["split"] == "holdout"]["name"].tolist()


def cmd_sets() -> None:
    keep = rounds.make_keep("base")
    SET_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for b in bases().itertuples():
        s = build_set(load_checkpoint(b.ck), b.seed, keep)
        out = []
        for arm in FIXED_ARMS:
            train, hold = split(s[arm])
            out += [{"arm": arm, "split": "train", "name": n} for n in train]
            out += [{"arm": arm, "split": "holdout", "name": n} for n in hold]
        pd.DataFrame(out).to_csv(set_path(b.run), index=False)
        rows.append({"run": b.run, "draws": s["draws"], "passed_filter": s["kept"],
                     "pass_rate": s["kept"] / s["draws"], "set_size": len(s["filtered"]),
                     "unfiltered_distinct": len(set(s["unfiltered"]))})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(SET_DIR.parent / "sets.csv", index=False)


# ---- first pass: fine-tuning -----------------------------------------------------------------
def finetune(ck: Path, arch: str, seed: int, train: list[str], holdout: list[str], out: Path,
             steps: list[int] | None = None, val: list[str] | None = None, real_train: list[str] | None = None,
             extra_meta: dict | None = None) -> Path:
    """Fine-tune one checkpoint on `train`; save a checkpoint at each of `steps`.

    Each saved checkpoint records the real validation loss (val_loss), the loss on the real
    training names, and the loss on this run's own held-out fine-tuning names (ft_holdout_loss)."""
    steps = steps or FT_STEPS
    val = load_split("val") if val is None else val
    real_train = load_split("train")[:2000] if real_train is None else real_train
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_checkpoint(ck)
    base_meta = dict(model.meta)
    opt = torch.optim.Adam(model.parameters(), lr=LR_SCALE * PRETRAIN_LR[arch])
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("step*.pt"):
        old.unlink()
    rows = []
    for step in range(1, max(steps) + 1):
        model.train()
        x, y = encode_batch([train[i] for i in rng.integers(0, len(train), BATCH)])
        logits, _ = model(x)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, len(SYMBOLS)), y.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in steps:
            row = {"step": step, "val_loss": model.loss(val), "train_loss": model.loss(real_train),
                   "ft_train_loss": model.loss(train[:2000]), "ft_holdout_loss": model.loss(holdout)}
            model.meta = {**base_meta, **row, "base_step": base_meta.get("step"),
                          "base_val_loss": base_meta.get("val_loss"), **(extra_meta or {})}
            torch.save(model.checkpoint(), out / f"step{step}.pt")
            rows.append({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    with open(out / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out


def chosen_step(run_dir: Path) -> int:
    """The first pass's reported checkpoint: lowest loss on the run's own held-out fine-tuning names."""
    log = pd.read_csv(run_dir / "log.csv")
    return int(log.loc[log["ft_holdout_loss"].idxmin(), "step"])


def _train_one(job: dict) -> str:
    torch.set_num_threads(2)
    train, hold = load_set(job["run"], job["arm"])
    name = fixed_run(job["arm"], job["run"])
    out = finetune(Path(job["ck"]), job["arch"], job["seed"], train, hold, ROOT / "checkpoints" / name,
                   extra_meta={"arm": f"fixed_{job['arm']}", "base_run": job["run"]})
    return f"{name}: reported step {chosen_step(out)}"


def cmd_train(workers: int = 4) -> None:
    jobs = [{"run": b.run, "arch": b.arch, "seed": b.seed, "ck": str(b.ck), "arm": arm}
            for b in bases().itertuples() for arm in FIXED_ARMS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(_train_one, jobs):
            print(line, flush=True)


# ---- both passes: every post-trained run -----------------------------------------------------
def post_runs(only: str = "all") -> pd.DataFrame:
    """One row per post-trained run that exists on disk: arm, base_run, arch, size, seed, dir, reported_step."""
    rows = []
    for b in bases().itertuples():
        common = {"base_run": b.run, "arch": b.arch, "size": b.size, "seed": b.seed, "base_step": b.step}
        if only in ("all", "fixed"):
            for arm in FIXED_ARMS:
                d = ROOT / "checkpoints" / fixed_run(arm, b.run)
                if (d / "log.csv").exists():
                    rows.append({**common, "arm": f"fixed_{arm}", "dir": d, "reported_step": chosen_step(d)})
        if only in ("all", "rounds"):
            for arm in rounds.ARMS:
                d = ROOT / "checkpoints" / rounds.run_name(arm, b.run)
                if (d / "log.csv").exists():
                    rows.append({**common, "arm": f"rounds_{arm}", "dir": d,
                                 "reported_step": int(pd.read_csv(d / "log.csv")["step"].max())})
    return pd.DataFrame(rows)


def trained_on(r, step: int) -> set[str]:
    """The names a post-trained run had trained on by `step`. r: a row of post_runs()."""
    if r.arm.startswith("fixed_"):
        return set(load_set(r.base_run, r.arm.removeprefix("fixed_"))[0])
    return rounds.used_before(Path(r.dir), step)


def ft_jobs(only: str = "all") -> list[dict]:
    jobs = []
    for r in post_runs(only).itertuples():
        log = pd.read_csv(Path(r.dir) / "log.csv").set_index("step")
        for step in log.index:
            extra = {"arm": r.arm, "base_run": r.base_run, "arch": r.arch, "size": r.size, "run_seed": r.seed,
                     "base_step": r.base_step, "real_train_loss": log.loc[step, "train_loss"],
                     "reported": bool(step == r.reported_step)}
            if "ft_holdout_loss" in log:
                extra["ft_holdout_loss"] = log.loc[step, "ft_holdout_loss"]
            jobs.append({"ck": Path(r.dir) / f"step{step}.pt", "extra": extra})
    return jobs


def cmd_score(judge: bool = True, only: str = "all") -> None:
    from scripts.eval_checkpoint import evaluate
    rows = evaluate(ft_jobs(only), out=OUT, fill_judge=judge)
    show = ["run", "step", "reported", "val_loss", "creativity_rate_judge", "creativity_rate_se",
            "creativity_rate_student", "novel_rate", "copy_rate"]
    print(rows[show].round(3).to_string(index=False))


def best_decoding(decoding: pd.DataFrame) -> pd.DataFrame:
    """Per starting checkpoint, the setting the OTHER seeds score highest (never its own)."""
    rows = []
    for arch, g in decoding.groupby("arch"):
        for seed in sorted(g["run_seed"].unique()):
            others = g[g["run_seed"] != seed].groupby(["temperature", "top_p"])["creativity_rate_judge"].mean()
            temp, top_p = others.idxmax()
            mine = g[(g["run_seed"] == seed) & (g["temperature"] == temp) & (g["top_p"] == top_p)].iloc[0]
            rows.append({"arch": arch, "run_seed": seed, "run": mine["run"], "checkpoint": mine["checkpoint"],
                         "temperature": temp, "top_p": top_p})
    return pd.DataFrame(rows)


def cmd_big(judge: bool = True) -> None:
    """10,000 names from every reported checkpoint: does the model still produce many distinct creative names?"""
    from scripts.eval_checkpoint import evaluate
    jobs, runs = [], post_runs()
    for b in bases().itertuples():
        common = {"base_run": b.run, "arch": b.arch, "size": b.size, "run_seed": b.seed}
        jobs.append({"ck": b.ck, "n": BIG_N, "seed": BIG_SEED, "extra": {**common, "arm": "base"}})
        for r in runs[runs["base_run"] == b.run].itertuples():
            jobs.append({"ck": Path(r.dir) / f"step{r.reported_step}.pt", "n": BIG_N, "seed": BIG_SEED,
                         "extra": {**common, "arm": r.arm}})
    dec = ROOT / "results" / "decoding.csv"
    if dec.exists():
        for r in best_decoding(pd.read_csv(dec)).itertuples():
            jobs.append({"ck": ROOT / r.checkpoint, "n": BIG_N, "seed": BIG_SEED, "temperature": r.temperature,
                         "top_p": r.top_p, "extra": {"base_run": r.run, "arch": r.arch, "size": "medium",
                                                     "run_seed": r.run_seed, "arm": "decoding"}})
    rows = evaluate(jobs, out=OUT_BIG, fill_judge=judge)
    print(rows[["run", "arm", "temperature", "top_p", "creativity_rate_judge", "creativity_rate_ngram", "copy_rate",
                "diversity"]].round(3).to_string(index=False))


def cmd_measures() -> None:
    """Every starting and post-trained checkpoint under all three versions of creativity, each also
    counting only names the run never trained on. A run that recites the names it was trained on
    scores as creative (they are novel against the real training set) without having gained anything.
    Uses the same 200 judged names per checkpoint as the headline; no API calls."""
    from cvl.estimate import PROVISIONAL_CUT, student_p_plausible
    from cvl.scorer import default_scorer
    from cvl.student import Student
    from scripts.sensitivity import domain_rate, judged_checkpoints
    scorer, student = default_scorer(), Student.load()
    cut = scorer.judge_cut if scorer.judge_cut is not None else PROVISIONAL_CUT
    b = bases()
    pre = pd.read_csv(ROOT / "results" / "checkpoints.csv")
    pre = pre[(pre["temperature"] == 1.0) & (pre["top_p"] == 1.0)].merge(b[["run", "step"]], on=["run", "step"])
    pre = pre.assign(arm="base", base_run=pre["run"])
    post = pd.read_csv(OUT)
    post = post[(post["temperature"] == 1.0) & (post["top_p"] == 1.0) & (post["n"] == 1000)]
    table = pd.concat([pre, post], ignore_index=True)
    runs = {(r.arm, r.base_run): r for r in post_runs().itertuples()}
    rows = []
    for r, n, t, idx, rating, probs in judged_checkpoints(table, scorer, student):
        own = set() if r.arm == "base" else trained_on(runs[(r.arm, r.base_run)], int(r.step))
        unseen = ~t["name"].isin(own).to_numpy()
        q, y = student_p_plausible(probs, cut), (rating >= cut).astype(float)
        path = ROOT / "results" / "samples" / r.run / f"step{int(r.step)}_t1_p1_s0.txt"
        names = path.read_text(encoding="utf-8").split("\n")[:-1]
        row = {"run": r.run, "step": int(r.step), "arm": r.arm, "base_run": r.base_run, "n": n,
               "trained_on_rate": float(np.mean([x in own for x in names]))}
        for v in VERSIONS:
            keep = rounds.passes(t, v)
            row[v], row[v + "_se"] = domain_rate(keep.astype(float), q, y, idx, n)
            row[v + "_unseen"], row[v + "_unseen_se"] = domain_rate((keep & unseen).astype(float), q, y, idx, n)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT_MEASURES, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["sets", "train", "score", "big", "measures"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", choices=["all", "fixed", "rounds"], default="all", help="score: which pass")
    ap.add_argument("--no-judge", action="store_true",
                    help="score and big: write the 3-gram and student columns only, and list what the judge still needs")
    args = ap.parse_args()
    {"sets": cmd_sets, "train": lambda: cmd_train(args.workers),
     "score": lambda: cmd_score(not args.no_judge, args.only), "big": lambda: cmd_big(not args.no_judge),
     "measures": cmd_measures}[args.stage]()
