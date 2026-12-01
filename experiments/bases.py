"""The starting checkpoints of the decoding sweep and the recovery experiments.

    experiment A (recover)  the overfit end of every large run: step 40,000
    experiment B (improve)  the lowest-loss checkpoint of every medium run

Both architectures, seeds 0 to 2: six checkpoints each. See docs/recovery_plan.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvl.data import ROOT  # noqa: E402

OVERFIT_STEP = 40000
SIZE_OF = {"A": "large", "B": "medium"}


def bases(summary: Path | None = None, checkpoints: Path | None = None) -> pd.DataFrame:
    """One row per starting checkpoint: experiment, run, arch, size, seed, step, ck, best_step."""
    s = pd.read_csv(summary or ROOT / "results" / "summary.csv")
    root = checkpoints or ROOT / "checkpoints"
    rows = []
    for exp, size in SIZE_OF.items():
        for r in s[s["size"] == size].sort_values(["arch", "seed"]).itertuples():
            step = OVERFIT_STEP if exp == "A" else int(r.best_step)
            rows.append({"experiment": exp, "run": r.run, "arch": r.arch, "size": size, "seed": int(r.seed),
                         "step": step, "best_step": int(r.best_step), "ck": root / r.run / f"step{step}.pt"})
    return pd.DataFrame(rows)
