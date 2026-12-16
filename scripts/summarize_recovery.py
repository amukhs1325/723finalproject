"""Post-training from the lowest-loss checkpoints: the tables, the check of each prediction, the figure.

    python scripts/summarize_recovery.py     # writes results/recovery.md and results/figures/recovery_plane.png

Reads results/checkpoints.csv and the sensitivity tables (pretraining), results/decoding.csv,
results/recovery.csv, results/recovery_measures.csv and results/recovery_big.csv. The design
and the predictions it checks are in docs/recovery_plan.md, written before the runs.

Three versions of creativity are carried side by side (base, atypical, no splice); see
experiments/rounds.py for the rules. Standard errors include the judged sample and the draw
of 1,000 names (scripts/summarize_runs.total_se).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvl.data import ROOT  # noqa: E402
from cvl.plots import ARCH_NAMES, INK, MUTED, SERIES, plt  # noqa: E402
from experiments.bases import bases  # noqa: E402
from experiments.recovery import VERSIONS, best_decoding  # noqa: E402
from scripts.summarize_runs import md_table, total_se  # noqa: E402

RESULTS = ROOT / "results"
VERSION_NAMES = {"base": "base", "atypical": "plausible but atypical", "nosplice": "not a splice"}
ARM_NAMES = {"base": "starting checkpoint (lowest loss)", "decoding": "best decoding setting",
             "fixed_unfiltered": "first pass, unfiltered", "fixed_filtered": "first pass, filtered",
             "rounds_unfiltered": "fresh samples, unfiltered", "rounds_base": "fresh samples, base filter",
             "rounds_atypical": "fresh samples, atypical filter", "rounds_nosplice": "fresh samples, no-splice filter"}
SENS_KEY = {"base": "base", "atypical": "atypical", "nosplice": "no_splice"}

def _frozen_note() -> str:
    import json
    from pathlib import Path
    cut = json.loads((Path(__file__).resolve().parents[1] / "scorer_config.json").read_text()).get("judge_cut")
    return (f"Judge cut {cut} from the frozen scorer." if cut is not None
            else "The judge cut is provisional (3.0) until the scorer freezes.")


FROZEN_NOTE = _frozen_note()



def mean_se(values, ses) -> tuple[float, float]:
    """Mean of per-seed values and the standard error of that mean from the per-seed errors."""
    values, ses = np.asarray(values, dtype=float), np.asarray(ses, dtype=float)
    return float(values.mean()), float(np.sqrt((ses ** 2).sum()) / len(ses))


def pm(m: float, se: float) -> str:
    return f"{m:.3f} ± {se:.3f}"


def load() -> dict:
    b = bases()
    pre = pd.read_csv(RESULTS / "checkpoints.csv")
    pre = pre[(pre["temperature"] == 1.0) & (pre["top_p"] == 1.0) & pre["step"].notna() & pre["run"].isin(b["run"])]
    sens = pd.concat([pd.read_csv(RESULTS / f) for f in ("sensitivity.csv", "sensitivity_transformer.csv")])
    sens = sens[sens["run"].isin(b["run"])]
    rec, dec = pd.read_csv(RESULTS / "recovery.csv"), pd.read_csv(RESULTS / "decoding.csv")
    meas, big = pd.read_csv(RESULTS / "recovery_measures.csv"), pd.read_csv(RESULTS / "recovery_big.csv")
    for v in VERSIONS:
        meas[v + "_tse"] = total_se(meas[v], meas[v + "_se"], meas["n"])
        meas[v + "_unseen_tse"] = total_se(meas[v + "_unseen"], meas[v + "_unseen_se"], meas["n"])
    rec = rec.merge(meas.drop(columns=["arm", "base_run", "n"]), on=["run", "step"], how="left")
    dec["c"], dec["c_se"] = dec["creativity_rate_judge"], total_se(dec["creativity_rate_judge"], dec["creativity_rate_se"], dec["n"])
    big["distinct"] = big["creativity_rate_judge"] * big["n"]
    big["distinct_se"] = total_se(big["creativity_rate_judge"], big["creativity_rate_se"], big["n"]) * big["n"]
    return {"bases": b, "pre": pre, "sens": sens, "rec": rec, "dec": dec, "meas": meas, "big": big}


def start_rows(t: dict, arch: str) -> pd.DataFrame:
    """The starting checkpoints of one architecture, with every measure."""
    b = t["bases"][t["bases"]["arch"] == arch]
    m = t["meas"][(t["meas"]["arm"] == "base") & t["meas"]["base_run"].isin(b["run"])]
    return m.merge(t["pre"], on=["run", "step"], suffixes=("", "_pre"))


def reported(t: dict, arch: str, arm: str) -> pd.DataFrame:
    r = t["rec"]
    return r[(r["arch"] == arch) & (r["arm"] == arm) & r["reported"]]


def headline(t: dict, arch: str) -> pd.DataFrame:
    """Every arm at its reported checkpoint, scored with the base version."""
    rows, big = [], t["big"][t["big"]["arch"] == arch]

    def distinct(arm):
        g = big[big["arm"] == arm]
        return f"{g['distinct'].mean():,.0f}" if len(g) else ""

    s = start_rows(t, arch)
    rows.append({"arm": ARM_NAMES["base"], "which": "", "creativity": pm(*mean_se(s["base"], s["base_tse"])),
                 "not counting names it trained on": "", "validation loss": f"{s['val_loss'].mean():.3f}",
                 "copies of training names": f"{s['copy_rate'].mean():.3f}", "copies of names it trained on": "",
                 "student-only rate": f"{s['creativity_rate_student'].mean():.3f}",
                 "distinct creative names in 10,000": distinct("base")})
    d = t["dec"][t["dec"]["arch"] == arch]
    pick = best_decoding(d)
    g = pd.concat([d[(d["run"] == p.run) & (d["temperature"] == p.temperature) & (d["top_p"] == p.top_p)]
                   for p in pick.itertuples()])
    which = ", ".join(dict.fromkeys(f"temperature {p.temperature:g}" if p.top_p == 1.0 else f"top-p {p.top_p:g}"
                                    for p in pick.itertuples()))
    loss = "infinite (top-p)" if g["val_loss_decoded"].isna().any() else f"{g['val_loss_decoded'].mean():.3f}"
    rows.append({"arm": ARM_NAMES["decoding"], "which": which, "creativity": pm(*mean_se(g["c"], g["c_se"])),
                 "not counting names it trained on": "", "validation loss": loss,
                 "copies of training names": f"{g['copy_rate'].mean():.3f}", "copies of names it trained on": "",
                 "student-only rate": f"{g['creativity_rate_student'].mean():.3f}",
                 "distinct creative names in 10,000": distinct("decoding")})
    for arm in list(ARM_NAMES)[2:]:
        g = reported(t, arch, arm)
        if not len(g):
            continue
        rows.append({"arm": ARM_NAMES[arm], "which": ", ".join(dict.fromkeys(f"step {int(x)}" for x in g["step"])),
                     "creativity": pm(*mean_se(g["base"], g["base_tse"])),
                     "not counting names it trained on": pm(*mean_se(g["base_unseen"], g["base_unseen_tse"])),
                     "validation loss": f"{g['val_loss'].mean():.3f}",
                     "copies of training names": f"{g['copy_rate'].mean():.3f}",
                     "copies of names it trained on": f"{g['trained_on_rate'].mean():.3f}",
                     "student-only rate": f"{g['creativity_rate_student'].mean():.3f}",
                     "distinct creative names in 10,000": distinct(arm)})
    return pd.DataFrame(rows)


def gains(t: dict) -> pd.DataFrame:
    """For each version: the starting rate, the rate at the last round of the arm trained for it, the gain."""
    rows = []
    for v in VERSIONS:
        for arch in [a for a in ARCH_NAMES if a in set(t["bases"]["arch"])]:
            s, g = start_rows(t, arch), reported(t, arch, f"rounds_{v}")
            if not len(g):
                continue
            (a, a_se), (b, b_se) = mean_se(s[v], s[v + "_tse"]), mean_se(g[v], g[v + "_tse"])
            u, u_se = mean_se(g[v + "_unseen"], g[v + "_unseen_tse"])
            gain, gain_se = b - a, float(np.hypot(a_se, b_se))
            rows.append({"version": VERSION_NAMES[v], "architecture": ARCH_NAMES[arch], "at the lowest-loss checkpoint": a,
                         "after 64 rounds": b, "gain": gain, "SE": gain_se, "gain / SE": gain / gain_se,
                         "gain as % of start": 100 * gain / a,
                         "gain not counting names it trained on": u - a,
                         "validation loss before": s["val_loss"].mean(), "validation loss after": g["val_loss"].mean(),
                         "_v": v, "_arch": arch, "_unseen_se": float(np.hypot(a_se, u_se))})
    return pd.DataFrame(rows)


def cross(t: dict, arch: str) -> pd.DataFrame:
    """Each arm's last round scored under each version (rows: what it was trained for)."""
    s = start_rows(t, arch)
    rows = [{"arm": ARM_NAMES["base"], **{VERSION_NAMES[v]: s[v].mean() for v in VERSIONS}}]
    for arm in ("rounds_unfiltered", "rounds_base", "rounds_atypical", "rounds_nosplice"):
        g = reported(t, arch, arm)
        if len(g):
            rows.append({"arm": ARM_NAMES[arm], **{VERSION_NAMES[v]: g[v].mean() for v in VERSIONS}})
    return pd.DataFrame(rows)


def curves(t: dict, arch: str, arm: str, v: str) -> pd.DataFrame:
    s = start_rows(t, arch)
    g = t["rec"][(t["rec"]["arch"] == arch) & (t["rec"]["arm"] == arm)].groupby("step").mean(numeric_only=True)
    rows = [{"round": 0, "step": 0, "creativity": s[v].mean(), "not counting names it trained on": s[v].mean(),
             "validation loss": s["val_loss"].mean(), "copies of training names": s["copy_rate"].mean(),
             "copies of names it trained on": 0.0, "student-only rate (base)": s["creativity_rate_student"].mean(),
             "judge rate (base)": s["base"].mean()}]
    for step in g.index:
        rows.append({"round": int(step) // 50, "step": int(step), "creativity": g.loc[step, v],
                     "not counting names it trained on": g.loc[step, v + "_unseen"], "validation loss": g.loc[step, "val_loss"],
                     "copies of training names": g.loc[step, "copy_rate"],
                     "copies of names it trained on": g.loc[step, "trained_on_rate"],
                     "student-only rate (base)": g.loc[step, "creativity_rate_student"], "judge rate (base)": g.loc[step, "base"]})
    return pd.DataFrame(rows)


def predictions(t: dict, gain: pd.DataFrame) -> pd.DataFrame:
    archs = [a for a in ARCH_NAMES if a in set(t["bases"]["arch"])]
    rows = []

    def record(pid, text, per_arch):
        rows.append({"": pid, "prediction": text, "holds": "yes" if all(ok for ok, _ in per_arch.values()) else "no",
                     **{ARCH_NAMES[a]: s for a, (_, s) in per_arch.items()}})

    for v in VERSIONS:
        tag, g = f" ({VERSION_NAMES[v]})", gain[gain["_v"] == v].set_index("_arch")
        if not len(g):
            continue
        record("R1" + tag, "after 64 rounds the filtered arm is more creative than the start, with higher validation loss",
               {a: (g.loc[a, "gain"] > 2 * g.loc[a, "SE"] and g.loc[a, "validation loss after"] > g.loc[a, "validation loss before"],
                    f"gain {g.loc[a, 'gain']:+.3f} ± {g.loc[a, 'SE']:.3f}, loss {g.loc[a, 'validation loss before']:.3f} to "
                    f"{g.loc[a, 'validation loss after']:.3f}") for a in archs})
        if v == "base":
            out = {}
            for a in archs:
                d = t["dec"][t["dec"]["arch"] == a]
                pick = best_decoding(d)
                dd = pd.concat([d[(d["run"] == p.run) & (d["temperature"] == p.temperature) & (d["top_p"] == p.top_p)]
                                for p in pick.itertuples()])
                (c, c_se), r = mean_se(dd["c"], dd["c_se"]), reported(t, a, "rounds_base")
                m, m_se = mean_se(r["base"], r["base_tse"])
                out[a] = (m - c > 2 * np.hypot(c_se, m_se), f"{m:.3f} against {c:.3f} (± {np.hypot(c_se, m_se):.3f})")
            record("R2" + tag, "it is more creative than the best decoding setting", out)
        out = {}
        for a in archs:
            s, u = start_rows(t, a), reported(t, a, "rounds_unfiltered")
            (x, x_se), (y, y_se) = mean_se(s[v], s[v + "_tse"]), mean_se(u[v], u[v + "_tse"])
            out[a] = (y - x <= 2 * np.hypot(x_se, y_se), f"unfiltered minus start {y - x:+.3f} ± {np.hypot(x_se, y_se):.3f}")
        record("R3" + tag, "the unfiltered arm is not more creative than the start", out)
        out = {}
        for a in archs:
            ok = g.loc[a, "gain not counting names it trained on"] > 2 * g.loc[a, "_unseen_se"]
            text = f"unseen-only gain {g.loc[a, 'gain not counting names it trained on']:+.3f} ± {g.loc[a, '_unseen_se']:.3f}"
            big = t["big"][t["big"]["arch"] == a]
            f, b = big[big["arm"] == f"rounds_{v}"], big[big["arm"] == "base"]
            if v == "base" and len(f) and len(b):
                se = float(np.hypot(*(np.sqrt((x["distinct_se"] ** 2).sum()) / len(x) for x in (f, b))))
                ok = ok and f["distinct"].mean() >= b["distinct"].mean() - 2 * se
                text += f"; distinct creative names in 10,000: {f['distinct'].mean():,.0f} against {b['distinct'].mean():,.0f}"
            out[a] = (ok, text)
        record("R4" + tag, "the gain survives the guards", out)
    out = {}
    for a in archs:
        r = t["rec"][(t["rec"]["arch"] == a) & (t["rec"]["step"] == 3200)]
        f, n = r[r["arm"] == "fixed_filtered"], r[r["arm"] == "rounds_base"]
        if len(f) and len(n):
            (x, x_se), (y, y_se) = mean_se(f["base"], f["base_tse"]), mean_se(n["base"], n["base_tse"])
            out[a] = (y - x > 2 * np.hypot(x_se, y_se), f"{y:.3f} against {x:.3f} (± {np.hypot(x_se, y_se):.3f})")
    if out:
        record("R5", "fresh samples end higher than the first pass at the same step (3,200)", out)
    return pd.DataFrame(rows)


def figure(t: dict, out: Path) -> Path:
    """One row per version, one column per architecture: the version's rate against validation loss."""
    archs = [a for a in ARCH_NAMES if a in set(t["bases"]["arch"])]
    fig, axes = plt.subplots(len(VERSIONS), len(archs), figsize=(4.6 * len(archs) + 0.6, 3.3 * len(VERSIONS) + 0.4),
                             squeeze=False, sharey=True, gridspec_kw={"hspace": 0.3, "wspace": 0.1})
    for i, v in enumerate(VERSIONS):
        for j, arch in enumerate(archs):
            ax = axes[i, j]
            ax.grid(color="#E6E6E6", linewidth=0.6)
            ax.set_axisbelow(True)
            s = start_rows(t, arch)
            x0, y0 = s["val_loss"].mean(), s[v].mean()
            pre = t["sens"][t["sens"]["run"].isin(s["run"])].groupby("step")[["val_loss", SENS_KEY[v]]].mean()
            ax.plot(pre["val_loss"], pre[SENS_KEY[v]], color=MUTED, linewidth=1.6, label="pretraining checkpoints")
            xs = [x0]
            if v == "base":
                d = t["dec"][(t["dec"]["arch"] == arch) & (t["dec"]["sweep"] == "temperature")]
                d = d.groupby("temperature")[["val_loss_decoded", "c"]].mean()
                ax.plot(d["val_loss_decoded"], d["c"], "-o", color=SERIES["orange"], linewidth=1.6, markersize=3,
                        label="temperature 0.5 to 1.5")
            for arm, color, label in (("rounds_unfiltered", SERIES["aqua"], "post-trained, unfiltered"),
                                      (f"rounds_{v}", SERIES["blue"], "post-trained for this version")):
                g = t["rec"][(t["rec"]["arch"] == arch) & (t["rec"]["arm"] == arm)].groupby("step").mean(numeric_only=True)
                if not len(g):
                    continue
                x = [x0] + g["val_loss"].tolist()
                ax.plot(x, [y0] + g[v].tolist(), "-o", color=color, linewidth=2, markersize=3.5, label=label)
                if arm != "rounds_unfiltered":
                    ax.plot(x, [y0] + g[v + "_unseen"].tolist(), color=color, linewidth=1.5, linestyle=(0, (4, 2)),
                            label="same, not counting names it trained on")
                xs += x
            ax.plot(x0, y0, "o", color=INK, markersize=8, zorder=7)
            ax.annotate("lowest loss", (x0, y0), textcoords="offset points", xytext=(8, -13), fontsize=8.5, color=INK)
            pad = 0.06 * (max(xs) - min(xs)) + 0.01
            ax.set_xlim(min(xs) - pad, max(xs) + pad)
            ax.set_ylim(0, 1)
            ax.set_title(f"{VERSION_NAMES[v]} · {ARCH_NAMES[arch]}", loc="left", fontsize=10, color=INK)
            if i == len(VERSIONS) - 1:
                ax.set_xlabel("validation loss (nats per symbol)")
            if j == 0:
                ax.set_ylabel("creativity rate")
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    t = load()
    archs = [a for a in ARCH_NAMES if a in set(t["bases"]["arch"])]
    gain = gains(t)
    md = ["# Post-training from the lowest-loss checkpoint", "",
          "Regenerate with `python scripts/summarize_recovery.py`. Design and predictions: `docs/recovery_plan.md`,",
          "written before these runs. Starting point: the lowest-loss checkpoint of each medium run, both",
          "architectures. Every number is the mean of 3 seeds; ± is its standard error (the judged sample plus the",
          "draw of 1,000 names). " + FROZEN_NOTE, "",
          "## How much does post-training add, under each version of creativity?", "",
          "Each row is the arm trained for that version, scored under that version, after 64 rounds of fresh",
          "samples (3,200 steps).", "",
          md_table(gain[[c for c in gain.columns if not c.startswith("_")]]), ""]
    for arch in archs:
        md += [f"**Every arm's last round under every version, {ARCH_NAMES[arch]}** (rows: what it was trained for)", "",
               md_table(cross(t, arch)), ""]
    md += ["## Every arm under the base version", "",
           "The reported checkpoint is the last round for the fresh-sample arms, and the lowest held-out loss for",
           "the first pass. The decoding setting is the one the other two seeds score highest.", ""]
    for arch in archs:
        md += [f"**{ARCH_NAMES[arch]}**", "", md_table(headline(t, arch)), ""]
    md += ["## The predictions", "", "A difference counts if it exceeds two standard errors, in both architectures.", "",
           md_table(predictions(t, gain).fillna("")), "",
           "## Round by round", "",
           "The arm trained for each version, scored under that version. The last two columns compare what the",
           "student (which chose the training names) says about the base rate with what the judge says.", ""]
    for v in VERSIONS:
        for arch in archs:
            if len(reported(t, arch, f"rounds_{v}")):
                md += [f"**{VERSION_NAMES[v]} · {ARCH_NAMES[arch]}**", "", md_table(curves(t, arch, f"rounds_{v}", v)), ""]
    (RESULTS / "recovery.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(figure(t, RESULTS / "figures" / "recovery_plane.png"))


if __name__ == "__main__":
    main()
