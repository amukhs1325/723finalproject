"""The starting checkpoints of the decoding sweep and the post-training experiments:
the lowest-loss checkpoint of every medium run, both architectures, seeds 0 to 2.

See docs/recovery_plan.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvl.data import ROOT  # noqa: E402

SIZE = "medium"


def bases(summary: Path | None = None, checkpoints: Path | None = None) -> pd.DataFrame:
    """One row per starting checkpoint: run, arch, size, seed, step, ck."""
    s = pd.read_csv(summary or ROOT / "results" / "summary.csv")
    root = checkpoints or ROOT / "checkpoints"
    rows = [{"run": r.run, "arch": r.arch, "size": SIZE, "seed": int(r.seed), "step": int(r.best_step),
             "ck": root / r.run / f"step{int(r.best_step)}.pt"}
            for r in s[s["size"] == SIZE].sort_values(["arch", "seed"]).itertuples()]
    return pd.DataFrame(rows)
