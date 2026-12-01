"""Recovery by rejection-sampling fine-tuning. Design and predictions: docs/recovery_plan.md.

    python experiments/recovery.py sets      # build the fine-tuning sets (no judge calls)
    python experiments/recovery.py train     # fine-tune every arm (no judge calls, minutes per run)
    python experiments/recovery.py score     # score the fine-tuned checkpoints (judge) -> results/recovery.csv
    python experiments/recovery.py big       # 10,000-name check of the reported checkpoints -> results/recovery_big.csv
    (score and big take --no-judge: 3-gram and student columns only, judge column left empty)
    python experiments/recovery.py fresh     # creativity not counting copies of a run's own fine-tuning names

Two experiments (experiments/bases.py): A starts from the overfit end of each large run,
B from the lowest-loss checkpoint of each medium run. Two arms each:

    filtered     fine-tune on the model's own samples that are novel and that the student
                 expects the judge to accept
    unfiltered   fine-tune on the same number of its own samples, taken as they come

The reported checkpoint of a fine-tuning run is the one with the lowest loss on the held-out
tenth of its own fine-tuning set (`chosen_step`). That never looks at creativity.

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
from experiments.bases import bases  # noqa: E402

ARMS = ["filtered", "unfiltered"]
FT_STEPS = [50, 100, 200, 400, 800, 1600, 3200]
PRETRAIN_LR = {"lstm": 2e-3, "transformer": 1e-3}
LR_SCALE, BATCH = 0.25, 128
TARGET, HOLDOUT_SHARE, MAX_DRAWS, CHUNK = 10_000, 0.1, 200_000, 20_000
POOL_SEED = 1000                      # evaluation always samples at seed 0
BIG_N, BIG_SEED = 10_000, 1
SET_DIR = ROOT / "results" / "recovery" / "sets"
OUT, OUT_BIG = ROOT / "results" / "recovery.csv", ROOT / "results" / "recovery_big.csv"


def ft_run(experiment: str, arm: str, run: str) -> str:
    return f"rec{experiment}_{arm}_{run}"


# ---- fine-tuning sets ------------------------------------------------------------------------
def default_keep():
    """The filter of the filtered arm: novel, inside the length gate, and plausible to the student."""
    from cvl.estimate import PROVISIONAL_CUT, student_p_plausible
    from cvl.scorer import default_scorer
    from cvl.student import Student
    scorer, student = default_scorer(), Student.load()
    cut = scorer.judge_cut if scorer.judge_cut is not None else PROVISIONAL_CUT

    def keep(names: list[str]) -> list[str]:
        t = scorer.table(names)
        cand = t[t["novel"] & t["gate_ok"] & t["first_occurrence"]]["name"].tolist()
        if not cand:
            return []
        q = student_p_plausible(student.predict(cand), cut)
        return [n for n, ok in zip(cand, q >= 0.5) if ok]
    return keep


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


def set_path(experiment: str, run: str) -> Path:
    return SET_DIR / f"{experiment}_{run}.csv"


def load_set(experiment: str, run: str, arm: str) -> tuple[list[str], list[str]]:
    d = pd.read_csv(set_path(experiment, run), keep_default_na=False)
    d = d[d["arm"] == arm]
    return d[d["split"] == "train"]["name"].tolist(), d[d["split"] == "holdout"]["name"].tolist()


def cmd_sets() -> None:
    keep = default_keep()
    SET_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for b in bases().itertuples():
        s = build_set(load_checkpoint(b.ck), b.seed, keep)
        out = []
        for arm in ARMS:
            train, hold = split(s[arm])
            out += [{"arm": arm, "split": "train", "name": n} for n in train]
            out += [{"arm": arm, "split": "holdout", "name": n} for n in hold]
        pd.DataFrame(out).to_csv(set_path(b.experiment, b.run), index=False)
        rows.append({"experiment": b.experiment, "run": b.run, "draws": s["draws"], "passed_filter": s["kept"],
                     "pass_rate": s["kept"] / s["draws"], "set_size": len(s["filtered"]),
                     "unfiltered_distinct": len(set(s["unfiltered"]))})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(SET_DIR.parent / "sets.csv", index=False)


# ---- fine-tuning -----------------------------------------------------------------------------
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
    """The reported checkpoint: lowest loss on the run's own held-out fine-tuning names."""
    log = pd.read_csv(run_dir / "log.csv")
    return int(log.loc[log["ft_holdout_loss"].idxmin(), "step"])


def _train_one(job: dict) -> str:
    torch.set_num_threads(2)
    train, hold = load_set(job["experiment"], job["run"], job["arm"])
    name = ft_run(job["experiment"], job["arm"], job["run"])
    out = finetune(Path(job["ck"]), job["arch"], job["seed"], train, hold, ROOT / "checkpoints" / name,
                   extra_meta={"experiment": job["experiment"], "arm": job["arm"], "base_run": job["run"]})
    return f"{name}: reported step {chosen_step(out)}"


def cmd_train(workers: int = 4) -> None:
    jobs = [{"experiment": b.experiment, "run": b.run, "arch": b.arch, "seed": b.seed, "ck": str(b.ck), "arm": arm}
            for b in bases().itertuples() for arm in ARMS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(_train_one, jobs):
            print(line, flush=True)


# ---- scoring ---------------------------------------------------------------------------------
def ft_jobs() -> list[dict]:
    jobs = []
    for b in bases().itertuples():
        for arm in ARMS:
            d = ROOT / "checkpoints" / ft_run(b.experiment, arm, b.run)
            log = pd.read_csv(d / "log.csv").set_index("step")
            pick = chosen_step(d)
            for step in log.index:
                jobs.append({"ck": d / f"step{step}.pt",
                             "extra": {"experiment": b.experiment, "arm": arm, "base_run": b.run, "arch": b.arch,
                                       "size": b.size, "run_seed": b.seed, "base_step": b.step,
                                       "ft_holdout_loss": log.loc[step, "ft_holdout_loss"],
                                       "ft_train_loss": log.loc[step, "ft_train_loss"],
                                       "real_train_loss": log.loc[step, "train_loss"], "chosen": step == pick}})
    return jobs


def cmd_score(judge: bool = True) -> None:
    from scripts.eval_checkpoint import evaluate
    rows = evaluate(ft_jobs(), out=OUT, fill_judge=judge)
    show = ["run", "step", "chosen", "val_loss", "ft_holdout_loss", "creativity_rate_judge", "creativity_rate_se",
            "novel_rate", "copy_rate"]
    print(rows[show].round(3).to_string(index=False))


def best_decoding(decoding: pd.DataFrame) -> pd.DataFrame:
    """Per starting checkpoint, the setting the OTHER seeds score highest (never its own)."""
    rows = []
    for (exp, arch), g in decoding.groupby(["experiment", "arch"]):
        for seed in sorted(g["run_seed"].unique()):
            others = g[g["run_seed"] != seed].groupby(["temperature", "top_p"])["creativity_rate_judge"].mean()
            temp, top_p = others.idxmax()
            mine = g[(g["run_seed"] == seed) & (g["temperature"] == temp) & (g["top_p"] == top_p)].iloc[0]
            rows.append({"experiment": exp, "arch": arch, "run_seed": seed, "run": mine["run"],
                         "checkpoint": mine["checkpoint"], "temperature": temp, "top_p": top_p})
    return pd.DataFrame(rows)


def cmd_big(judge: bool = True) -> None:
    """10,000 names from every reported checkpoint: does the model still produce many distinct creative names?"""
    from scripts.eval_checkpoint import evaluate
    jobs = []
    for b in bases().itertuples():
        common = {"experiment": b.experiment, "base_run": b.run, "arch": b.arch, "size": b.size, "run_seed": b.seed}
        jobs.append({"ck": b.ck, "n": BIG_N, "seed": BIG_SEED, "extra": {**common, "arm": "base"}})
        if b.experiment == "A":           # early stopping: the same run's lowest-loss checkpoint
            jobs.append({"ck": b.ck.parent / f"step{b.best_step}.pt", "n": BIG_N, "seed": BIG_SEED,
                         "extra": {**common, "arm": "early_stopping"}})
        for arm in ARMS:
            d = ROOT / "checkpoints" / ft_run(b.experiment, arm, b.run)
            jobs.append({"ck": d / f"step{chosen_step(d)}.pt", "n": BIG_N, "seed": BIG_SEED,
                         "extra": {**common, "arm": arm}})
    dec = ROOT / "results" / "decoding.csv"
    if dec.exists():
        for r in best_decoding(pd.read_csv(dec)).itertuples():
            b = bases().query("experiment == @r.experiment and run == @r.run").iloc[0]
            jobs.append({"ck": ROOT / r.checkpoint, "n": BIG_N, "seed": BIG_SEED, "temperature": r.temperature,
                         "top_p": r.top_p, "extra": {"experiment": r.experiment, "base_run": r.run, "arch": r.arch,
                                                     "size": b["size"], "run_seed": r.run_seed, "arm": "decoding"}})
    rows = evaluate(jobs, out=OUT_BIG, fill_judge=judge)
    print(rows[["run", "arm", "temperature", "top_p", "creativity_rate_judge", "creativity_rate_ngram", "copy_rate",
                "diversity"]].round(3).to_string(index=False))


def cmd_fresh() -> None:
    """For every fine-tuned checkpoint: the creativity rate counting only names that are NOT in the
    run's own fine-tuning set. A model that memorized its 9,000 fine-tuning names scores as creative
    (they are novel against the real training set) without having regained anything. No API calls."""
    from cvl.estimate import PROVISIONAL_CUT, student_p_plausible
    from cvl.scorer import default_scorer
    from cvl.student import Student
    from scripts.sensitivity import domain_rate, judged_checkpoints
    scorer, student = default_scorer(), Student.load()
    cut = scorer.judge_cut if scorer.judge_cut is not None else PROVISIONAL_CUT
    table = pd.read_csv(OUT)
    table = table[(table["temperature"] == 1.0) & (table["top_p"] == 1.0) & (table["n"] == 1000)]
    rows = []
    for r, n, t, idx, rating, probs in judged_checkpoints(table, scorer, student):
        own = set(load_set(r.experiment, r.base_run, r.arm)[0])
        mine = t["name"].isin(own).to_numpy()
        q, y = student_p_plausible(probs, cut), (rating >= cut).astype(float)
        fresh, fresh_se = domain_rate((~mine).astype(float), q, y, idx, n)
        path = ROOT / "results" / "samples" / r.run / f"step{int(r.step)}_t1_p1_s0.txt"
        names = path.read_text(encoding="utf-8").split("\n")[:-1]
        rows.append({"run": r.run, "step": int(r.step), "creativity_fresh": fresh, "creativity_fresh_se": fresh_se,
                     "own_copy_rate": float(np.mean([x in own for x in names]))})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "recovery_fresh.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["sets", "train", "score", "big", "fresh"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-judge", action="store_true",
                    help="score and big: write the 3-gram and student columns only, and list what the judge still needs")
    args = ap.parse_args()
    {"sets": cmd_sets, "train": lambda: cmd_train(args.workers), "score": lambda: cmd_score(not args.no_judge),
     "big": lambda: cmd_big(not args.no_judge), "fresh": cmd_fresh}[args.stage]()
