"""Decoding sweep on neural checkpoints: can a sampling setting buy creativity for free?

    python experiments/decoding.py                 # samples, judges new names, writes results/decoding.csv
    python experiments/decoding.py --no-judge      # sample and list what the judge would need

Every starting checkpoint of the recovery experiments (experiments/bases.py) is sampled at
temperature 0.5 to 1.5 with top-p 1, and at top-p 0.5 to 0.95 with temperature 1: the same
grid as the bigram baseline, 1,000 names each at seed 0, scored like every other checkpoint.

Two extra columns make the settings comparable with trained checkpoints:
    val_loss_decoded   validation loss of the distribution actually sampled from (the model's
                       probabilities after temperature), nats per symbol, end marker counted
    val_coverage       share of validation names the setting can still produce. Top-p removes
                       symbols, so some real names get probability zero; then val_loss_decoded
                       is left empty, because the loss is infinite.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvl.data import ROOT, load_split  # noqa: E402
from cvl.reference_lm import encode_batch  # noqa: E402
from cvl.sampling import adjust, load_checkpoint  # noqa: E402
from experiments.bases import bases  # noqa: E402

OUT = ROOT / "results" / "decoding.csv"
TEMPS = [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5]
TOP_PS = [0.5, 0.7, 0.8, 0.9, 0.95]
SETTINGS = [("temperature", t, t, 1.0) for t in TEMPS] + [("top_p", p, 1.0, p) for p in TOP_PS]


@torch.no_grad()
def decoded_val_loss(model, names: list[str], temperature: float = 1.0, top_p: float = 1.0) -> tuple[float, float]:
    """(loss in nats per symbol under the decoded distribution, share of names it can produce).

    The loss is nan unless every name is covered."""
    model.eval()
    total, count, covered = 0.0, 0, 0
    for i in range(0, len(names), 1024):
        x, y = encode_batch(names[i:i + 1024])
        logits, _ = model(x)
        probs = torch.softmax(logits.double(), -1).numpy()
        b, t, v = probs.shape
        probs = adjust(probs.reshape(-1, v), temperature, top_p).reshape(b, t, v)
        y = y.numpy()
        real = y != -100
        p = np.take_along_axis(probs, np.where(real, y, 0)[..., None], 2)[..., 0]
        ok = np.where(real, p > 0, True).all(1)
        covered += int(ok.sum())
        use = real & ok[:, None]
        total += float(-np.log(p[use]).sum())
        count += int(use.sum())
    coverage = covered / len(names)
    return (total / count if covered == len(names) else float("nan")), coverage


def jobs(table=None, val: list[str] | None = None) -> list[dict]:
    table = bases() if table is None else table
    val = load_split("val") if val is None else val
    out = []
    for b in table.itertuples():
        model = load_checkpoint(b.ck)
        for sweep, value, temp, top_p in SETTINGS:
            loss, coverage = decoded_val_loss(model, val, temp, top_p)
            out.append({"ck": b.ck, "temperature": temp, "top_p": top_p,
                        "extra": {"experiment": b.experiment, "arch": b.arch, "size": b.size, "run_seed": b.seed,
                                  "sweep": sweep, "value": value, "val_loss_decoded": loss, "val_coverage": coverage}})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    from scripts.eval_checkpoint import evaluate
    rows = evaluate(jobs(), out=OUT, fill_judge=not args.no_judge)
    show = ["run", "experiment", "sweep", "value", "val_loss_decoded", "val_coverage", "creativity_rate_judge",
            "creativity_rate_se", "novel_rate", "copy_rate"]
    print(rows[show].round(3).to_string(index=False))
    print(f"\nwrote {len(rows)} rows to {OUT.relative_to(ROOT)}")
