"""Error analysis: a sheet of generated names to label by hand, and the table that comes out of it.

    python scripts/error_sheet.py make       # writes outputs/error_analysis/sheet.csv (+ key.csv, not committed)
    python scripts/error_sheet.py page       # writes outputs/error_analysis/label_app.html, a click-through page
    python scripts/error_sheet.py import F   # the page's result text (file, or - for stdin) -> label column of sheet.csv
    python scripts/error_sheet.py analyze    # after labeling: writes results/error_analysis.md

The names come from the lowest-loss checkpoint of every medium run (both architectures,
1,000 samples each at temperature 1). 150 are drawn so that every way the scorer can
rule on a name is covered, including the rulings a person is most likely to disagree with:

    exact copy 10 · respelling 25 · near copy 25 · derived 25 · novel but implausible 35 · creative 30

The sheet shows each name next to its nearest training name and nothing else. What the
scorer said is in key.csv, which the labeler must not open before labeling.

Labels (one per name, typed in the `label` column):
    good       works as a new fantasy name
    variant    the same name as the one beside it, or a trivial respelling of it
    fragment   reads as a piece of a name, or two names run together
    gibberish  unpronounceable or random
    real       an ordinary real-world name or word, not a fantasy name
    other      anything else; say what in `note`
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cvl.data import ROOT  # noqa: E402

OUT = ROOT / "outputs" / "error_analysis"
QUOTA = {"copy": 10, "respelling": 25, "near_copy": 25, "derived": 25, "implausible": 35, "creative": 30}
LABELS = ["good", "variant", "fragment", "gibberish", "real", "other"]
SEED = 723


def pool() -> pd.DataFrame:
    """Every distinct name sampled from the lowest-loss medium checkpoints, with the scorer's ruling."""
    from cvl.scorer import default_scorer
    scorer = default_scorer()
    s = pd.read_csv(ROOT / "results" / "summary.csv")
    parts = []
    for r in s[s["size"] == "medium"].itertuples():
        path = ROOT / "results" / "samples" / r.run / f"step{int(r.best_step)}_t1_p1_s0.txt"
        t = scorer.table(path.read_text(encoding="utf-8").split("\n")[:-1], strict=False)
        t = t[t["first_occurrence"] & (t["name"] != "")].assign(run=r.run, arch=r.arch)
        parts.append(t)
    t = pd.concat(parts).drop_duplicates("name").reset_index(drop=True)
    rating = t["name"].map(scorer.judge.rating)
    cut = scorer.judge_cut if scorer.judge_cut is not None else 3.0
    plausible = np.where(rating.notna(), rating >= cut, t["plausible_ngram"])    # the judge where it has rated
    t["ruling"] = np.where(~t["gate_ok"], "gate", np.where(t["tier"] != "novel", t["tier"],
                           np.where(plausible, "creative", "implausible")))
    t["judge_rating"] = rating
    return t


def make() -> None:
    t = pool()
    rng = np.random.default_rng(SEED)
    picks = []
    for ruling, k in QUOTA.items():
        g = t[t["ruling"] == ruling].sort_values("name")
        picks.append(g.iloc[rng.choice(len(g), size=min(k, len(g)), replace=False)])
    d = pd.concat(picks).iloc[rng.permutation(sum(len(p) for p in picks))].reset_index(drop=True)
    d.insert(0, "id", range(1, len(d) + 1))
    OUT.mkdir(parents=True, exist_ok=True)
    sheet = d[["id", "name", "nearest"]].rename(columns={"nearest": "nearest_training_name"}).assign(label="", note="")
    sheet.to_csv(OUT / "sheet.csv", index=False)
    d[["id", "name", "ruling", "tier", "novelty", "nearest", "sound_match", "meaning_sim", "meaning_nearest", "splice",
       "plausibility", "judge_rating", "run", "arch"]].to_csv(OUT / "key.csv", index=False)
    print(f"wrote {len(sheet)} names to {OUT / 'sheet.csv'}")
    print(d["ruling"].value_counts().to_string())


def page() -> None:
    """One self-contained HTML page that shows the sheet one name at a time (hosted on GitHub Pages)."""
    import json
    sheet = pd.read_csv(OUT / "sheet.csv", keep_default_na=False)
    items = [{"id": int(r.id), "name": r.name_, "near": r.nearest_training_name}
             for r in sheet.rename(columns={"name": "name_"}).itertuples()]
    html = (Path(__file__).resolve().parent / "error_label_page.html").read_text(encoding="utf-8")
    assert html.count("/*ITEMS*/[]") == 1
    (OUT / "label_app.html").write_text(html.replace("/*ITEMS*/[]", json.dumps(items, ensure_ascii=False)), encoding="utf-8")
    print(f"{len(items)} names; page at {OUT / 'label_app.html'}")


def parse(text: str) -> tuple[str, dict[int, tuple[str, str]]]:
    """The page's result text -> (labeler, {id: (label, note)}). Refuses anything malformed."""
    import csv
    lines = [ln for ln in text.replace("\r", "").split("\n") if ln.strip()]
    if not lines or lines[0].strip() != "CVL-ERRORS v1" or lines[-1].strip() != "END":
        sys.exit("not a complete result block: it starts with 'CVL-ERRORS v1' and ends with 'END'")
    if not lines[1].startswith("labeler:"):
        sys.exit("second line should be 'labeler: <name>'")
    who, out = lines[1].split(":", 1)[1].strip(), {}
    for row in csv.reader(lines[2:-1]):
        if len(row) not in (2, 3) or row[1] not in LABELS:
            sys.exit(f"bad row: {row}")
        out[int(row[0])] = (row[1], row[2] if len(row) == 3 else "")
    return who, out


def import_result(path: str | None) -> None:
    text = sys.stdin.read() if path in (None, "-") else Path(path).read_text(encoding="utf-8")
    who, labels = parse(text)
    sheet = pd.read_csv(OUT / "sheet.csv", keep_default_na=False)
    missing = sorted(set(sheet["id"]) - set(labels))
    extra = sorted(set(labels) - set(sheet["id"]))
    if missing or extra:
        sys.exit(f"ids do not match the sheet: {len(missing)} missing (e.g. {missing[:5]}), {len(extra)} unknown")
    sheet["label"] = sheet["id"].map(lambda i: labels[i][0])
    sheet["note"] = sheet["id"].map(lambda i: labels[i][1])
    sheet.to_csv(OUT / "sheet.csv", index=False)
    (OUT / "labeler.txt").write_text(who + "\n", encoding="utf-8")
    print(f"imported {len(labels)} labels from {who}: " + ", ".join(f"{k} {v}" for k, v in sheet["label"].value_counts().items()))


def analyze() -> None:
    from scripts.summarize_runs import md_table
    sheet = pd.read_csv(OUT / "sheet.csv", keep_default_na=False)
    sheet["label"] = sheet["label"].str.strip().str.lower()
    bad = sheet[~sheet["label"].isin(LABELS)]
    if len(bad):
        sys.exit(f"{len(bad)} rows have no valid label (ids {bad['id'].tolist()[:10]} ...); labels are {LABELS}")
    d = sheet.merge(pd.read_csv(OUT / "key.csv"), on=["id", "name"])
    order = [r for r in QUOTA if r in set(d["ruling"])]
    tab = pd.crosstab(d["ruling"], d["label"]).reindex(index=order, columns=LABELS, fill_value=0)
    tab = pd.concat([tab.sum(1).rename("names"), tab], axis=1)
    agree = {"creative": ["good"], "implausible": ["fragment", "gibberish"], "copy": ["variant"],
             "respelling": ["variant"], "near_copy": ["variant"], "derived": ["variant"]}
    tab["labeler agrees"] = [f"{100 * tab.loc[r, agree[r]].sum() / tab.loc[r, 'names']:.0f}%" for r in tab.index]
    md = ["# Error analysis", "",
          f"{len(d)} names from the lowest-loss medium checkpoints, labeled by hand without seeing the scorer's ruling.",
          "Regenerate with `python scripts/error_sheet.py analyze`.", "",
          "Rows: what the scorer ruled. Columns: what the labeler called the name. \"Labeler agrees\" counts",
          "`good` for creative, `fragment` or `gibberish` for implausible, and `variant` for the four copy rulings.", "",
          md_table(tab.reset_index().rename(columns={"ruling": "scorer ruling"})), ""]
    for ruling, want in [("creative", "good"), ("implausible", "good"), ("derived", "good"), ("respelling", "good")]:
        g = d[d["ruling"] == ruling]
        hit = g[g["label"] != want] if ruling == "creative" else g[g["label"] == want]
        what = "scored creative, labeled otherwise" if ruling == "creative" else f"ruled {ruling.replace('_', ' ')}, labeled good"
        md += [f"**{what} ({len(hit)} of {len(g)}):** " + ", ".join(
            f"{r.name_} ({r.label}{', near ' + r.nearest if ruling != 'implausible' else ''})"
            for r in hit.rename(columns={"name": "name_"}).itertuples()) or f"**{what}:** none", ""]
    (ROOT / "results" / "error_analysis.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["make", "page", "import", "analyze"])
    ap.add_argument("file", nargs="?", help="for import: the result text file, or - for stdin")
    a = ap.parse_args()
    {"make": make, "page": page, "import": lambda: import_result(a.file), "analyze": analyze}[a.command]()
