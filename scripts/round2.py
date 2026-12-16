"""Second rating round: do people accept the names the post-trained models produce?

    python scripts/round2.py make              # pick the names, build the rating page, judge the names
    python scripts/round2.py import <file>     # a rater's result text -> outputs/human_study/rater_<name>_round2.csv
    python scripts/round2.py analyze           # after rating: results/round2.md

Why. Post-training raised the judge-based creativity rate from about 0.70 to about 0.80, and
roughly doubled the two originality versions. The judge is the only thing that has graded
those names, the student that picked the training names is being played, and the names
changed character (longer, more apostrophes and hyphens). This round asks people the same
question as the first round, on names from six sources, shown blind and mixed together:

    start            the lowest-loss checkpoint
    decoding         the same checkpoint at its best top-p setting
    base_r4          post-trained with the base filter, after 4 rounds
    base_r64         the same, after 64 rounds
    atypical_r64     post-trained with the atypical filter, after 64 rounds
    nosplice_r64     post-trained with the no-splice filter, after 64 rounds

30 names per source: 15 from the LSTM runs and 15 from the transformer runs, drawn at random
from the distinct novel names in the 1,000-name evaluation samples of the three seeds. Those
are exactly the names the judge is asked about, so the share people accept can be set
against the share the judge accepts, source by source. Ten names are shown twice.

The page is the first round's page with a new name list (outputs/human_study/round2/
rating_app_round2.html). key.csv says where each name came from and is not committed; raters
must not open it. Rater files stay out of git until everyone has rated.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvl.data import ROOT  # noqa: E402

STUDY = ROOT / "outputs" / "human_study"
OUT = STUDY / "round2"
PER_CELL, REPEATS, SEED = 15, 10, 723
HEADER = "CVL-RATINGS r2"
SOURCES = {"start": "lowest-loss checkpoint", "decoding": "best top-p setting", "base_r4": "base filter, 4 rounds",
           "base_r64": "base filter, 64 rounds", "atypical_r64": "atypical filter, 64 rounds",
           "nosplice_r64": "no-splice filter, 64 rounds"}


def sample_files() -> pd.DataFrame:
    """One row per source, architecture and seed: the evaluation sample to draw from."""
    from experiments.bases import bases
    from experiments.recovery import best_decoding
    from experiments.rounds import run_name
    samples = ROOT / "results" / "samples"
    pick = best_decoding(pd.read_csv(ROOT / "results" / "decoding.csv")).set_index("run")
    rows = []
    for b in bases().itertuples():
        p = pick.loc[b.run]
        files = {"start": samples / b.run / f"step{b.step}_t1_p1_s0.txt",
                 "decoding": samples / b.run / f"step{b.step}_t{p['temperature']:g}_p{p['top_p']:g}_s0.txt",
                 "base_r4": samples / run_name("base", b.run) / "step200_t1_p1_s0.txt",
                 "base_r64": samples / run_name("base", b.run) / "step3200_t1_p1_s0.txt",
                 "atypical_r64": samples / run_name("atypical", b.run) / "step3200_t1_p1_s0.txt",
                 "nosplice_r64": samples / run_name("nosplice", b.run) / "step3200_t1_p1_s0.txt"}
        rows += [{"source": s, "arch": b.arch, "run": b.run, "file": f} for s, f in files.items()]
    return pd.DataFrame(rows)


def build_page(names: list[tuple[int, str]], repeats: list[int]) -> str:
    """The first round's page with this round's names and wording."""
    html = (STUDY / "rating_app.html").read_text(encoding="utf-8")
    data = json.dumps({"A": [[i, n] for i, n in names], "B": [], "repeats": repeats}, separators=(",", ":"))
    html, k = re.subn(r"const DATA = \{.*\};", lambda _: f"const DATA = {data};", html, count=1)
    assert k == 1, "could not find the name list in the first round's page"
    swaps = [('const KEY = "name-rating-study-v1";', 'const KEY = "name-rating-study-round2";'),
             ("<title>Name Rating Study</title>", "<title>Name Rating Study, Round 2</title>"),
             ('el("h1", {text: "Name rating study"})', 'el("h1", {text: "Name rating study, round 2"})'),
             ("About 15 minutes. Two parts: rate 130 names from 1 to 5, then answer yes or no on 60 pairs of names.",
              f"About 10 minutes. Rate {len(names) + len(repeats)} names from 1 to 5. Same question as the first round."),
             ('header("Part 1 of 2 · names", QUESTION_A)', 'header("Names", QUESTION_A)'),
             ('"CVL-RATINGS v1"', f'"{HEADER}"')]
    for old, new in swaps:
        assert html.count(old) == 1, f"the first round's page changed: {old[:40]!r}"
        html = html.replace(old, new)
    return html


def make() -> None:
    from cvl.scorer import default_scorer
    from cvl.student import Student
    scorer, student = default_scorer(), Student.load()
    rng = np.random.default_rng(SEED)
    files = sample_files()
    pools, shares = {}, []
    for (source, arch), g in files.groupby(["source", "arch"], sort=False):
        names, novel = [], []
        for f in g["file"]:
            draws = Path(f).read_text(encoding="utf-8").split("\n")[:-1]
            t = scorer.table(draws, strict=False)
            keep = t[t["novel"] & t["gate_ok"] & t["first_occurrence"]]
            names += keep["name"].tolist()
            novel.append(len(keep) / len(draws))
        pools[(source, arch)] = sorted(set(names))
        shares.append({"source": source, "arch": arch, "novel_share": float(np.mean(novel)), "pool": len(pools[(source, arch)])})
    picked, taken = [], set()
    for (source, arch), pool in pools.items():
        pool = [n for n in pool if n not in taken]
        for n in [pool[i] for i in rng.choice(len(pool), size=PER_CELL, replace=False)]:
            picked.append({"name": n, "source": source, "arch": arch})
            taken.add(n)
    d = pd.DataFrame(picked).iloc[rng.permutation(len(picked))].reset_index(drop=True)
    d.insert(0, "id", range(1, len(d) + 1))
    repeats = sorted(int(i) for i in rng.choice(d["id"], size=REPEATS, replace=False))
    scorer.judge.fill(d["name"].tolist())
    t = scorer.table(d["name"].tolist(), strict=False).set_index("name")
    d["judge"] = [scorer.judge.rating(n) for n in d["name"]]
    d["student"] = student.rating(d["name"].tolist())
    d["ngram_percentile"], d["splice"], d["nearest"] = (t.loc[d["name"], c].to_numpy() for c in ("plausibility", "splice", "nearest"))
    OUT.mkdir(parents=True, exist_ok=True)
    d[["id", "name"]].to_csv(OUT / "sheet.csv", index=False)
    d.to_csv(OUT / "key.csv", index=False)
    pd.DataFrame(shares).to_csv(OUT / "sources.csv", index=False)
    (OUT / "repeats.json").write_text(json.dumps(repeats))
    (OUT / "rating_app_round2.html").write_text(build_page(list(zip(d["id"], d["name"])), repeats), encoding="utf-8")
    print(f"{len(d)} names from {len(SOURCES)} sources, {len(repeats)} shown twice; page at {OUT / 'rating_app_round2.html'}")


def parse(text: str) -> tuple[str, dict[int, tuple[int, int]], dict[int, tuple[int, int]]]:
    """(rater, first ratings, repeat ratings) from the page's result text. Ratings map id -> (value, ms)."""
    lines = [x.strip() for x in text.strip().splitlines() if x.strip()]
    if not lines or lines[0] != HEADER or lines[-1] != "END":
        raise ValueError(f"not a complete round-2 result: it must start with '{HEADER}' and end with 'END'")
    rater = lines[1].split(":", 1)[1].strip()
    first, again = {}, {}
    for line in lines[2:-1]:
        kind, i, v, ms = line.split(",")
        if not 1 <= int(v) <= 5:
            raise ValueError("a rating is out of range")
        (first if kind == "A" else again)[int(i)] = (int(v), int(ms))
    return rater, first, again


def import_result(path: str | None) -> None:
    rater, first, again = parse(Path(path).read_text(encoding="utf-8") if path else sys.stdin.read())
    sheet = pd.read_csv(OUT / "sheet.csv", keep_default_na=False)
    missing = [i for i in sheet["id"] if i not in first]
    if missing:
        sys.exit(f"incomplete: {len(missing)} names unanswered (e.g. ids {missing[:5]}); ask {rater} to finish and resend")
    sheet.assign(rating=[first[i][0] for i in sheet["id"]], ms=[first[i][1] for i in sheet["id"]],
                 second=[again[i][0] if i in again else None for i in sheet["id"]]) \
        .to_csv(STUDY / f"rater_{rater}_round2.csv", index=False)
    print(f"imported {rater}: {len(sheet)} names, {len(again)} repeats, median "
          f"{np.median([ms for _, ms in first.values()]) / 1000:.1f} s per name")


def analyze() -> None:
    from cvl.agreement import krippendorff_alpha
    from cvl.estimate import PROVISIONAL_CUT
    from cvl.scorer import default_scorer
    from scripts.summarize_runs import md_table
    scorer = default_scorer()
    cut = scorer.judge_cut if scorer.judge_cut is not None else PROVISIONAL_CUT
    files = sorted(STUDY.glob("rater_*_round2.csv"))
    if not files:
        sys.exit("no round-2 ratings yet (outputs/human_study/rater_<name>_round2.csv)")
    raters = {f.stem[6:-7]: pd.read_csv(f, keep_default_na=False).set_index("id") for f in files}
    key = pd.read_csv(OUT / "key.csv", keep_default_na=False).set_index("id")
    r = pd.DataFrame({name: d["rating"] for name, d in raters.items()})
    key["human"] = r.mean(axis=1)
    key["human_ok"], key["judge_ok"] = key["human"] >= 3, key["judge"] >= cut
    shares = pd.read_csv(OUT / "sources.csv").groupby("source")["novel_share"].mean()
    md = ["# Second rating round: names from the post-trained models", "",
          "Regenerate with `python scripts/round2.py analyze`. Same question and scale as the first round.",
          f"{r.shape[1]} rater(s): {', '.join(r.columns)}. {len(key)} names, 30 per source, shown blind and mixed.", ""]
    if r.shape[1] > 1:
        alpha = krippendorff_alpha([[int(v) for v in row] for row in r.to_numpy()], "ordinal")
        pair = r.corr(method="spearman")
        mean_pair = np.mean([pair.iloc[i, j] for i in range(len(pair)) for j in range(i)])
        md += [f"Krippendorff's alpha (ordinal) {alpha:.3f}; mean rater-to-rater Spearman {mean_pair:.3f}.", ""]
    for name, d in raters.items():
        rep = d[d["second"].astype(str).str.strip() != ""]
        if len(rep):
            second = rep["second"].astype(float)
            md += [f"{name} gave a repeated name the same rating {np.mean(rep['rating'] == second):.0%} of the time, "
                   f"within one point {np.mean((rep['rating'] - second).abs() <= 1):.0%}.", ""]
    rows = []
    for s, label in SOURCES.items():
        g = key[key["source"] == s]
        h, j = g["human_ok"].mean(), g["judge_ok"].mean()
        se = float(np.sqrt(h * (1 - h) / len(g)))
        rows.append({"source": label, "names": len(g), "mean human rating": g["human"].mean(),
                     "mean judge rating": g["judge"].mean(), "people accept": h, "judge accepts": j,
                     "judge minus people": j - h, "SE of people's share": se,
                     "novel names per sample": shares[s], "creativity by people": shares[s] * h,
                     "creativity by the judge, same names": shares[s] * j})
    md += ["## By source", "",
           "Accept means a mean rating of 3 or more for people, and the judge's cut for the judge. Creativity is",
           "the share of samples that are novel times the share of those that are accepted.", "",
           md_table(pd.DataFrame(rows)), "",
           f"Across all {len(key)} names: Spearman between the mean human rating and the judge "
           f"{key['human'].corr(key['judge'], method='spearman'):.3f}; same yes/no on "
           f"{np.mean(key['human_ok'] == key['judge_ok']):.0%} of names.", ""]
    marks = key.assign(marks=key["name"].str.contains("['-]"))
    m = marks.groupby("marks")[["human", "judge", "human_ok", "judge_ok"]].mean()
    if len(m) == 2:
        md += ["## Names with an apostrophe or a hyphen", "",
               md_table(m.reset_index().rename(columns={"marks": "has one", "human": "mean human rating",
                                                        "judge": "mean judge rating", "human_ok": "people accept",
                                                        "judge_ok": "judge accepts"})
                        .assign(names=marks.groupby("marks").size().to_numpy())), ""]
    (ROOT / "results" / "round2.md").write_text("\n".join(md), encoding="utf-8")
    key.to_csv(OUT / "analysis.csv")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("make")
    sub.add_parser("import").add_argument("file", nargs="?")
    sub.add_parser("analyze")
    args = ap.parse_args()
    {"make": make, "import": lambda: import_result(args.file), "analyze": analyze}[args.cmd]()
