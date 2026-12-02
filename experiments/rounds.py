"""Post-training with fresh samples every round. Design and predictions: docs/recovery_plan.md.

    python experiments/rounds.py train       # 24 runs: 4 arms x 6 starting checkpoints (no judge calls)

From the lowest-loss checkpoint of each medium run, a run is 64 rounds. Each round draws
5,000 names from the model as it is now, keeps the ones the arm's filter passes and that no
earlier round of the run trained on, and trains 50 steps on them. Arms:

    base        novel, inside the length gate, student expects the judge to accept
    atypical    base, and 3-gram percentile below 0.5
    nosplice    base, and not a splice of two training names
    unfiltered  the draws as they come (the control)

Checkpoints after rounds 1, 2, 4, 8, 16, 32, 64 go to checkpoints/post_rounds_{arm}_{run}/,
with log.csv (saved checkpoints), rounds.csv (every round: drawn, passed, new) and
used.csv.gz (every name the run trained on, with its round). Scoring is experiments/recovery.py.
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

ARMS = ["base", "atypical", "nosplice", "unfiltered"]
ROUNDS, ROUND_SAMPLES, ROUND_STEPS = 64, 5000, 50
SAVE_ROUNDS = [1, 2, 4, 8, 16, 32, 64]
PRETRAIN_LR = {"lstm": 2e-3, "transformer": 1e-3}
LR_SCALE, BATCH = 0.25, 128
POOL_SEED = 1000                      # evaluation samples at seed 0, the 10,000-name check at seed 1
ATYPICAL_BELOW = 0.5


def run_name(arm: str, run: str) -> str:
    return f"post_rounds_{arm}_{run}"


def passes(table: pd.DataFrame, version: str) -> np.ndarray:
    """Which rows of a scorer table the version's rule keeps, before plausibility is checked.

    The same rules scripts/sensitivity.py scores with (there the judge decides plausibility)."""
    m = (table["novel"] & table["gate_ok"]).to_numpy(dtype=bool)
    if version == "atypical":
        m = m & (table["plausibility"].to_numpy() < ATYPICAL_BELOW)
    elif version == "nosplice":
        m = m & ~table["splice"].to_numpy(dtype=bool)
    elif version != "base":
        raise ValueError(version)
    return m


def make_keep(version: str):
    """The filter of one arm: the version's rule, with the student standing in for the judge."""
    from cvl.estimate import PROVISIONAL_CUT, student_p_plausible
    from cvl.scorer import default_scorer
    from cvl.student import Student
    scorer, student = default_scorer(), Student.load()
    cut = scorer.judge_cut if scorer.judge_cut is not None else PROVISIONAL_CUT

    def keep(names: list[str]) -> list[str]:
        t = scorer.table(names, strict=False)
        cand = t[passes(t, version) & t["first_occurrence"].to_numpy()]["name"].tolist()
        if not cand:
            return []
        q = student_p_plausible(student.predict(cand), cut)
        return [n for n, ok in zip(cand, q >= 0.5) if ok]
    return keep


def post_train(ck: Path, arch: str, seed: int, out: Path, keep=None, rounds: int = ROUNDS,
               samples: int = ROUND_SAMPLES, steps: int = ROUND_STEPS, save: list[int] | None = None,
               val: list[str] | None = None, real_train: list[str] | None = None, extra_meta: dict | None = None) -> Path:
    """One run. keep(names) -> the names to train on; None trains on the raw draws."""
    from cvl.scorer import clean_sample
    save = SAVE_ROUNDS if save is None else save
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
    used: dict[str, int] = {}
    per_round, saved = [], []
    for r in range(1, rounds + 1):
        draws = [n for n in (clean_sample(x) for x in sample(model, samples, seed=POOL_SEED + seed + 10 * r)) if n]
        if keep is None:
            pool, passed = draws, len(draws)
        else:
            ok = keep(draws)
            pool, passed = [n for n in ok if n not in used], len(ok)
        for n in pool:
            used.setdefault(n, r)
        per_round.append({"round": r, "drawn": len(draws), "passed": passed, "new": len(pool)})
        for _ in range(steps if pool else 0):
            model.train()
            x, y = encode_batch([pool[i] for i in rng.integers(0, len(pool), BATCH)])
            logits, _ = model(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, len(SYMBOLS)), y.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if r in save:
            row = {"step": r * steps, "round": r, "val_loss": model.loss(val), "train_loss": model.loss(real_train)}
            model.meta = {**base_meta, **row, "base_step": base_meta.get("step"),
                          "base_val_loss": base_meta.get("val_loss"), **(extra_meta or {})}
            torch.save(model.checkpoint(), out / f"step{r * steps}.pt")
            saved.append({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    for name, rows in (("log.csv", saved), ("rounds.csv", per_round)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    pd.DataFrame({"name": list(used), "round": list(used.values())}).to_csv(out / "used.csv.gz", index=False)
    return out


def used_before(run_dir: Path, step: int, steps: int = ROUND_STEPS) -> set[str]:
    """Every name the run had trained on by the time it saved the checkpoint at `step`."""
    u = pd.read_csv(run_dir / "used.csv.gz", keep_default_na=False)
    return set(u[u["round"] <= step // steps]["name"])


def _one(job: dict) -> str:
    torch.set_num_threads(1)
    keep = None if job["arm"] == "unfiltered" else make_keep(job["arm"])
    out = post_train(Path(job["ck"]), job["arch"], job["seed"], ROOT / "checkpoints" / run_name(job["arm"], job["run"]),
                     keep=keep, extra_meta={"arm": f"rounds_{job['arm']}", "base_run": job["run"]})
    r = pd.read_csv(out / "rounds.csv")
    first, last = r.iloc[0], r.iloc[-1]
    return (f"{out.name}: pass rate {first['passed'] / first['drawn']:.3f} -> {last['passed'] / last['drawn']:.3f}, "
            f"new names in the last round {int(last['new'])}")


def cmd_train(workers: int, arms: list[str]) -> None:
    jobs = [{"run": b.run, "arch": b.arch, "seed": b.seed, "ck": str(b.ck), "arm": arm}
            for arm in arms for b in bases().itertuples()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(_one, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["train"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--arm", nargs="+", default=ARMS, choices=ARMS)
    args = ap.parse_args()
    cmd_train(args.workers, args.arm)
