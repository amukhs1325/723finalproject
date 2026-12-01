"""Decoding sweep and recovery: the tables, the check of each prediction, and the figure.

    python scripts/summarize_recovery.py     # writes results/recovery.md and results/figures/recovery_plane.png

Reads results/checkpoints.csv (pretraining), results/decoding.csv, results/recovery.csv and,
when it exists, results/recovery_big.csv. The design and the predictions it checks are in
docs/recovery_plan.md, written before the runs.

Creativity is the judge-based rate when every row involved has one. Until then the 3-gram
version is used and every table says so: that is a preview, not the test, because the
predictions are about the judge-based rate.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvl.data import ROOT  # noqa: E402
from cvl.plots import ARCH_NAMES, INK, MUTED, SERIES, plt  # noqa: E402
from experiments.bases import bases  # noqa: E402
from experiments.recovery import ARMS, best_decoding, load_set  # noqa: E402
from scripts.summarize_runs import md_table, total_se  # noqa: E402

RESULTS = ROOT / "results"
EXPERIMENTS = {"A": "A, recover: from the overfit end of the large runs",
               "B": "B, improve: from the lowest-loss checkpoint of the medium runs"}
ARM_NAMES = {"base": "starting checkpoint", "early_stopping": "early stopping (same run, lowest loss)",
             "decoding": "best decoding setting", "unfiltered": "fine-tuned, unfiltered", "filtered": "fine-tuned, filtered"}
COLORS = {"pretraining": MUTED, "temperature": SERIES["orange"], "unfiltered": SERIES["aqua"], "filtered": SERIES["blue"]}


def with_score(d: pd.DataFrame, judged: bool) -> pd.DataFrame:
    d = d.copy()
    d["c"] = d["creativity_rate_judge"] if judged else d["creativity_rate_ngram"]
    d["c_se"] = total_se(d["c"], d["creativity_rate_se"].fillna(0) if judged else 0.0, d["n"])
    return d


def own_copies(rec: pd.DataFrame) -> pd.Series:
    """Share of each row's samples that are exact copies of that run's own fine-tuning names."""
    out = []
    for r in rec.itertuples():
        train, _ = load_set(r.experiment, r.base_run, r.arm)
        path = RESULTS / "samples" / r.run / f"step{int(r.step)}_t1_p1_s0.txt"
        names = path.read_text(encoding="utf-8").split("\n")[:-1]
        out.append(float(np.mean([n in set(train) for n in names])) if names else float("nan"))
    return pd.Series(out, index=rec.index)


def load() -> dict:
    pre = pd.read_csv(RESULTS / "checkpoints.csv")
    pre = pre[(pre["temperature"] == 1.0) & (pre["top_p"] == 1.0) & pre["step"].notna()]
    dec, rec = pd.read_csv(RESULTS / "decoding.csv"), pd.read_csv(RESULTS / "recovery.csv")
    big = pd.read_csv(RESULTS / "recovery_big.csv") if (RESULTS / "recovery_big.csv").exists() else None
    b = bases()
    pre = pre[pre["run"].isin(b["run"])]
    judged = all(t["creativity_rate_judge"].notna().all() for t in (pre, dec, rec) + ((big,) if big is not None else ()))
    rec = with_score(rec, judged)
    fresh = RESULTS / "recovery_fresh.csv"
    if fresh.exists():                       # written by `experiments/recovery.py fresh`
        rec = rec.merge(pd.read_csv(fresh), on=["run", "step"], how="left")
        rec["fresh_se"] = total_se(rec["creativity_fresh"], rec["creativity_fresh_se"], rec["n"])
    else:
        rec["own_copy_rate"], rec["creativity_fresh"], rec["fresh_se"] = own_copies(rec), np.nan, np.nan
    return {"pre": with_score(pre, judged), "dec": with_score(dec, judged), "rec": rec,
            "big": with_score(big, judged) if big is not None else None, "bases": b, "judged": judged}


def arm_rows(t: dict) -> pd.DataFrame:
    """One row per experiment, architecture, seed and arm: the reported checkpoint or setting of each."""
    rows = []
    pick = best_decoding(t["dec"].assign(creativity_rate_judge=t["dec"]["c"]))
    for b in t["bases"].itertuples():
        run = t["pre"][t["pre"]["run"] == b.run].set_index("step")
        key = {"experiment": b.experiment, "arch": b.arch, "seed": b.seed, "base_run": b.run}

        def add(arm, r, loss, setting="", own=float("nan"), fresh=float("nan"), fresh_se=float("nan")):
            rows.append({**key, "arm": arm, "c": r["c"], "c_se": r["c_se"], "val_loss": loss, "copy_rate": r["copy_rate"],
                         "own_copy_rate": own, "fresh": fresh, "fresh_se": fresh_se, "novel_rate": r["novel_rate"],
                         "setting": setting})
        add("base", run.loc[b.step], run.loc[b.step, "val_loss"])
        if b.experiment == "A":
            add("early_stopping", run.loc[b.best_step], run.loc[b.best_step, "val_loss"], f"step {b.best_step}")
        p = pick[(pick["experiment"] == b.experiment) & (pick["run"] == b.run)].iloc[0]
        d = t["dec"][(t["dec"]["run"] == b.run) & (t["dec"]["experiment"] == b.experiment) &
                     (t["dec"]["temperature"] == p["temperature"]) & (t["dec"]["top_p"] == p["top_p"])].iloc[0]
        add("decoding", d, d["val_loss_decoded"],
            f"temperature {p['temperature']:g}" if p["top_p"] == 1.0 else f"top-p {p['top_p']:g}")
        for arm in ARMS:
            f = t["rec"][(t["rec"]["base_run"] == b.run) & (t["rec"]["experiment"] == b.experiment) &
                         (t["rec"]["arm"] == arm) & t["rec"]["chosen"]].iloc[0]
            add(arm, f, f["val_loss"], f"step {int(f['step'])}", f["own_copy_rate"], f["creativity_fresh"], f["fresh_se"])
    out = pd.DataFrame(rows)
    if t["big"] is not None:
        g = t["big"].assign(distinct=t["big"]["c"] * t["big"]["n"], distinct_se=t["big"]["c_se"] * t["big"]["n"])
        g = g.rename(columns={"run_seed": "seed"})[["experiment", "base_run", "arm", "distinct", "distinct_se"]]
        out = out.merge(g, on=["experiment", "base_run", "arm"], how="left")
    return out


def mean_of_seeds(g: pd.DataFrame) -> pd.Series:
    k = len(g)
    s = {"c": g["c"].mean(), "se": float(np.sqrt((g["c_se"] ** 2).sum()) / k), "val_loss": g["val_loss"].mean(),
         "copy_rate": g["copy_rate"].mean(), "own_copy_rate": g["own_copy_rate"].mean(),
         "fresh": g["fresh"].mean(), "fresh_se": float(np.sqrt((g["fresh_se"] ** 2).sum()) / k),
         "novel_rate": g["novel_rate"].mean(), "setting": ", ".join(dict.fromkeys(g["setting"])) if g["setting"].any() else ""}
    if "distinct" in g:
        s["distinct"], s["distinct_se"] = g["distinct"].mean(), float(np.sqrt((g["distinct_se"] ** 2).sum()) / k)
    return pd.Series(s)


def curve_at(dec: pd.DataFrame, loss: float) -> tuple[float, float]:
    """Creativity of the temperature curve at a given validation loss (the better of its two branches)."""
    d = dec[dec["sweep"] == "temperature"].groupby("temperature")[["val_loss_decoded", "c", "c_se"]].mean()
    k = len(dec["run_seed"].unique())
    best = (-1.0, 0.0)
    for branch in (d[d.index <= 1.0], d[d.index >= 1.0]):
        branch = branch.sort_values("val_loss_decoded")
        x = branch["val_loss_decoded"].to_numpy()
        if len(x) < 2 or loss > x.max():
            continue
        c = float(np.interp(loss, x, branch["c"]))
        if c > best[0]:
            best = (c, float(np.interp(loss, x, branch["c_se"])) / np.sqrt(k))
    return best


def predictions(t: dict, arms: pd.DataFrame, means: pd.DataFrame) -> pd.DataFrame:
    def m(exp, arch, arm, col="c"):
        return means.loc[(exp, arch, arm), col]

    def diff(exp, arch, a, b):
        d, se = m(exp, arch, a) - m(exp, arch, b), float(np.hypot(m(exp, arch, a, "se"), m(exp, arch, b, "se")))
        return d, se

    def show(d, se):
        return f"{d:+.3f} ± {se:.3f}"

    archs = [a for a in ARCH_NAMES if a in set(arms["arch"])]
    rows = []

    def record(pid, text, per_arch):
        ok = all(v for v, _ in per_arch.values())
        rows.append({"": pid, "prediction": text, "holds": "yes" if ok else "no",
                     **{ARCH_NAMES[a]: s for a, (_, s) in per_arch.items()}})

    out = {}
    for a in archs:
        ds = [diff("A", a, "filtered", other) for other in ("base", "unfiltered", "decoding")]
        out[a] = (all(d > 2 * se for d, se in ds), "vs. start " + show(*ds[0]) + "; vs. unfiltered " + show(*ds[1]) +
                  "; vs. decoding " + show(*ds[2]))
    record("A1", "filtered fine-tuning beats the overfit start, the unfiltered arm and the best decoding setting", out)
    out = {}
    for a in archs:
        d, se = diff("A", a, "filtered", "early_stopping")
        out[a] = (d <= 2 * se, "filtered minus early stopping " + show(d, se))
    record("A2", "it does not beat stopping early", out)
    out = {}
    for a in archs:
        g = t["dec"][(t["dec"]["experiment"] == "A") & (t["dec"]["arch"] == a)].groupby(["temperature", "top_p"])["c"].mean()
        early = m("A", a, "early_stopping")
        out[a] = (g.max() < early - 0.10, f"best setting {g.max():.3f}, early stopping {early:.3f}")
    record("A3", "no decoding setting gets an overfit model within 0.10 of its lowest-loss checkpoint", out)
    out = {}
    for a in archs:
        d, se = diff("B", a, "filtered", "base")
        dl = m("B", a, "filtered", "val_loss") - m("B", a, "base", "val_loss")
        out[a] = (d > 2 * se and dl > 0, f"creativity {show(d, se)}, validation loss {dl:+.3f}")
    record("B1", "filtered fine-tuning from the loss minimum raises creativity and validation loss", out)
    out = {}
    for a in archs:
        d, se = diff("B", a, "unfiltered", "base")
        out[a] = (d <= 2 * se, "unfiltered minus start " + show(d, se))
    record("B2", "unfiltered fine-tuning does not raise creativity", out)
    out = {}
    for a in archs:
        loss = m("B", a, "filtered", "val_loss")
        c, se = curve_at(t["dec"][(t["dec"]["experiment"] == "B") & (t["dec"]["arch"] == a)], loss)
        d, dse = m("B", a, "filtered") - c, float(np.hypot(m("B", a, "filtered", "se"), se))
        out[a] = (c >= 0 and d > 2 * dse, f"at loss {loss:.3f}: filtered minus temperature curve " + show(d, dse))
    record("B3", "at equal validation loss the filtered model beats the temperature curve", out)
    if "distinct" in means:
        out = {}
        for a in archs:
            f, b = m("B", a, "filtered", "distinct"), m("B", a, "base", "distinct")
            se = float(np.hypot(m("B", a, "filtered", "distinct_se"), m("B", a, "base", "distinct_se")))
            out[a] = (f >= b - 2 * se, f"distinct creative names in 10,000: {f:,.0f} against {b:,.0f} (± {se:,.0f})")
        record("B4", "the gain is not a collapse onto few names", out)
    return pd.DataFrame(rows)


def path_section(t: dict) -> list[str]:
    """Every fine-tuning checkpoint, not only the reported one. Exploratory: the plan named one checkpoint."""
    rec, md = t["rec"], ["## The whole fine-tuning path", "",
                         "Not the planned comparison: the plan reports one checkpoint per run, chosen by held-out loss, and",
                         "that rule turned out to stop within 50 to 200 steps. These tables show what happens further on.",
                         "\"Without its own names\" is the creativity rate when exact copies of the run's own 9,000",
                         "fine-tuning names do not count. Mean of 3 seeds.", ""]
    for exp in EXPERIMENTS:
        for arch in [a for a in ARCH_NAMES if a in set(rec["arch"])]:
            base = t["pre"].merge(t["bases"][(t["bases"]["experiment"] == exp) & (t["bases"]["arch"] == arch)][["run", "step"]],
                                  on=["run", "step"])
            rows = [{"step": 0, "validation loss": base["val_loss"].mean(), "filtered: creativity": base["c"].mean(),
                     "filtered: without its own names": base["c"].mean(), "filtered: copies of its own names": 0.0,
                     "filtered: copies of training names": base["copy_rate"].mean(),
                     "unfiltered: creativity": base["c"].mean()}]
            g = rec[(rec["experiment"] == exp) & (rec["arch"] == arch)]
            f, u = (g[g["arm"] == arm].groupby("step").mean(numeric_only=True) for arm in ("filtered", "unfiltered"))
            for step in f.index:
                rows.append({"step": int(step), "validation loss": f.loc[step, "val_loss"],
                             "filtered: creativity": f.loc[step, "c"],
                             "filtered: without its own names": f.loc[step, "creativity_fresh"],
                             "filtered: copies of its own names": f.loc[step, "own_copy_rate"],
                             "filtered: copies of training names": f.loc[step, "copy_rate"],
                             "unfiltered: creativity": u.loc[step, "c"]})
            md += [f"**{exp} · {ARCH_NAMES[arch]}**", "", md_table(pd.DataFrame(rows)), ""]
            k = len(g["run_seed"].unique())
            fm, um = g[g["arm"] == "filtered"], g[g["arm"] == "unfiltered"]
            d = fm["c"].mean() - um["c"].mean()
            se = float(np.hypot(np.sqrt((fm["c_se"] ** 2).sum()) / len(fm), np.sqrt((um["c_se"] ** 2).sum()) / len(um)))
            db = fm["c"].mean() - base["c"].mean()
            seb = float(np.hypot(np.sqrt((fm["c_se"] ** 2).sum()) / len(fm), np.sqrt((base["c_se"] ** 2).sum()) / k))
            md += [f"Averaged over all {len(f)} checkpoints: filtered minus unfiltered {d:+.3f} ± {se:.3f}; "
                   f"filtered minus the starting checkpoint {db:+.3f} ± {seb:.3f}.", ""]
    return md


def figure(t: dict, out: Path) -> Path:
    """Creativity against validation loss: the pretraining path, the temperature curve, both fine-tuning paths."""
    archs = [a for a in ARCH_NAMES if a in set(t["bases"]["arch"])]
    fig, axes = plt.subplots(2, len(archs), figsize=(4.4 * len(archs) + 0.6, 7.4), squeeze=False,
                             gridspec_kw={"hspace": 0.28, "wspace": 0.12}, sharey=True)
    for i, exp in enumerate(EXPERIMENTS):
        for j, arch in enumerate(archs):
            ax = axes[i, j]
            ax.grid(color="#E6E6E6", linewidth=0.6)
            ax.set_axisbelow(True)
            b = t["bases"][(t["bases"]["experiment"] == exp) & (t["bases"]["arch"] == arch)]
            pre = t["pre"][t["pre"]["run"].isin(b["run"])].groupby("step")[["val_loss", "c"]].mean()
            start = pre.loc[b["step"].iloc[0]] if exp == "A" else t["pre"][t["pre"]["run"].isin(b["run"])].merge(
                b[["run", "step"]], on=["run", "step"])[["val_loss", "c"]].mean()
            ax.plot(pre["val_loss"], pre["c"], color=COLORS["pretraining"], linewidth=1.6, label="pretraining checkpoints")
            dec = t["dec"][(t["dec"]["experiment"] == exp) & (t["dec"]["arch"] == arch) & (t["dec"]["sweep"] == "temperature")]
            d = dec.groupby("temperature")[["val_loss_decoded", "c"]].mean()
            ax.plot(d["val_loss_decoded"], d["c"], "-o", color=COLORS["temperature"], linewidth=1.8, markersize=3.5,
                    label="temperature 0.5 to 1.5")
            xs = [start["val_loss"]]
            for arm in ("unfiltered", "filtered"):
                f = t["rec"][(t["rec"]["experiment"] == exp) & (t["rec"]["arch"] == arch) & (t["rec"]["arm"] == arm)]
                path = f.groupby("step")[["val_loss", "c"]].mean().sort_index()
                x, y = [start["val_loss"]] + path["val_loss"].tolist(), [start["c"]] + path["c"].tolist()
                ax.plot(x, y, "-o", color=COLORS[arm], linewidth=2, markersize=3.5, label=f"fine-tuned, {arm}")
                if arm == "filtered" and f["creativity_fresh"].notna().all():
                    fresh = f.groupby("step")[["val_loss", "creativity_fresh"]].mean().sort_index()
                    ax.plot([start["val_loss"]] + fresh["val_loss"].tolist(), [start["c"]] + fresh["creativity_fresh"].tolist(),
                            color=COLORS[arm], linewidth=1.6, linestyle=(0, (4, 2)),
                            label="filtered, not counting its own fine-tuning names")
                picked = f[f["chosen"]][["val_loss", "c"]].mean()
                ax.plot(picked["val_loss"], picked["c"], "o", color=COLORS[arm], markersize=9, markeredgecolor="white",
                        markeredgewidth=1.5, zorder=6)
                xs += x
            ax.plot(start["val_loss"], start["c"], "o", color=INK, markersize=8, zorder=7)
            ax.annotate("start", (start["val_loss"], start["c"]), textcoords="offset points", xytext=(7, -12),
                        fontsize=8.5, color=INK)
            lo, hi = min(min(xs), pre["val_loss"].min()), max(max(xs), start["val_loss"])
            pad = 0.08 * (hi - lo) + 0.02
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(0, 1)
            ax.set_title(f"{exp} · {ARCH_NAMES[arch]} · {b['size'].iloc[0]}", loc="left", fontsize=10, color=INK)
            ax.set_xlabel("validation loss (nats per symbol)")
            if j == 0:
                ax.set_ylabel("creativity rate" + ("" if t["judged"] else " (3-gram version)"))
            if i == 1 and j == 0:               # the lower panels are empty below 0.4
                ax.legend(frameon=False, fontsize=8, loc="lower left", title="large dot: reported checkpoint",
                          title_fontsize=8)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    t = load()
    arms = arm_rows(t)
    means = arms.groupby(["experiment", "arch", "arm"]).apply(mean_of_seeds, include_groups=False)
    note = ("Creativity is the judge-based rate." if t["judged"] else
            "**Preview.** Judge ratings for these samples are not in yet, so creativity here is the 3-gram version. "
            "The predictions are about the judge-based rate; rerun this script once the judge columns are filled.")
    md = ["# Decoding sweep and recovery", "",
          "Regenerate with `python scripts/summarize_recovery.py`. Design and predictions: `docs/recovery_plan.md`,",
          "written before these runs. " + note, "",
          "Each number is the mean of 3 seeds; ± is its standard error (the judged sample plus the draw of 1,000 names).",
          "The fine-tuned checkpoint",
          "is the one with the lowest loss on its own held-out fine-tuning names, and the decoding setting is",
          "the one the other two seeds score highest.", ""]
    for exp, title in EXPERIMENTS.items():
        md += [f"## Experiment {title}", ""]
        rows = []
        for arch in [a for a in ARCH_NAMES if a in set(arms["arch"])]:
            for arm in ARM_NAMES:
                if (exp, arch, arm) not in means.index:
                    continue
                r = means.loc[(exp, arch, arm)]
                row = {"architecture": ARCH_NAMES[arch], "arm": ARM_NAMES[arm], "which": r["setting"],
                       "creativity": f"{r['c']:.3f} ± {r['se']:.3f}",
                       "validation loss": "infinite (top-p)" if pd.isna(r["val_loss"]) else f"{r['val_loss']:.3f}",
                       "copies of training names": f"{r['copy_rate']:.3f}",
                       "copies of its own fine-tuning names": "" if pd.isna(r["own_copy_rate"]) else f"{r['own_copy_rate']:.3f}",
                       "creativity without those": "" if pd.isna(r["fresh"]) else f"{r['fresh']:.3f} ± {r['fresh_se']:.3f}",
                       "novel": f"{r['novel_rate']:.3f}"}
                if "distinct" in r and not pd.isna(r["distinct"]):
                    row["distinct creative names in 10,000"] = f"{r['distinct']:,.0f}"
                rows.append(row)
        md += [md_table(pd.DataFrame(rows).fillna("")), ""]
    md += ["## The predictions", "",
           "A difference counts if it exceeds two standard errors, in both architectures.", "",
           md_table(predictions(t, arms, means).fillna("")), ""]
    md += path_section(t)
    sets = pd.read_csv(RESULTS / "recovery" / "sets.csv")
    sets = sets.merge(t["bases"][["experiment", "run", "arch"]], on=["experiment", "run"])
    g = sets.groupby(["experiment", "arch"])[["draws", "pass_rate", "set_size", "unfiltered_distinct"]].mean().reset_index()
    md += ["## Fine-tuning sets", "",
           "Names drawn from the starting checkpoint, the share that passed the filter, and how many distinct",
           "names the unfiltered arm's equally sized set holds. Mean of 3 seeds.", "", md_table(g), ""]
    (RESULTS / "recovery.md").write_text("\n".join(md), encoding="utf-8")
    arms.to_csv(RESULTS / "recovery_arms.csv", index=False)
    print("\n".join(md))
    print(figure(t, RESULTS / "figures" / "recovery_plane.png"))


if __name__ == "__main__":
    main()
