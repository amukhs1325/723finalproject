"""Tests for the decoding sweep and the recovery experiment (toy models, no judge, no network)."""
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NAMES = ["thorin", "mira", "eldan", "kaelith", "bryn", "sorrel", "vexa", "dorian"] * 25


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from training.train_lstm import train_run
    root = tmp_path_factory.mktemp("ck")
    out = train_run("small", seed=1, steps=120, out_root=root, train=NAMES, val=NAMES[:8], quiet=True)
    return out / "step120.pt"


def test_decoded_loss_at_temperature_one_is_the_validation_loss(tiny):
    from cvl.sampling import load_checkpoint
    from experiments.decoding import decoded_val_loss
    model = load_checkpoint(tiny)
    loss, coverage = decoded_val_loss(model, NAMES[:8])
    assert abs(loss - model.loss(NAMES[:8])) < 1e-6 and coverage == 1.0
    cold, _ = decoded_val_loss(model, NAMES[:8], temperature=0.5)
    assert cold != pytest.approx(loss)
    # greedy-like truncation cannot produce every name, and then the loss is not a number
    loss_p, coverage_p = decoded_val_loss(model, ["zzqx", "thorin"], top_p=0.05)
    assert coverage_p < 1.0 and math.isnan(loss_p)


def test_the_sweep_is_the_baseline_grid():
    from experiments.decoding import SETTINGS
    assert len(SETTINGS) == 13 and ("temperature", 1.0, 1.0, 1.0) in SETTINGS
    assert all(top_p == 1.0 for kind, _, _, top_p in SETTINGS if kind == "temperature")
    assert all(temp == 1.0 for kind, _, temp, _ in SETTINGS if kind == "top_p")


def test_fine_tuning_set_keeps_only_what_the_filter_passes(tiny):
    from cvl.sampling import load_checkpoint
    from experiments.recovery import build_set, split
    seen = set(NAMES)
    keep = lambda names: [n for n in dict.fromkeys(names) if n not in seen and len(n) >= 3]  # noqa: E731
    s = build_set(load_checkpoint(tiny), seed=0, keep=keep, target=40, max_draws=4000, chunk=500)
    assert len(s["filtered"]) == len(set(s["filtered"])) <= 40
    assert not set(s["filtered"]) & seen
    assert len(s["unfiltered"]) == len(s["filtered"]) and s["draws"] <= 4000
    train, hold = split(s["filtered"])
    assert len(hold) == max(1, round(len(s["filtered"]) * 0.1)) and train + hold == s["filtered"]
    again = build_set(load_checkpoint(tiny), seed=0, keep=keep, target=40, max_draws=4000, chunk=500)
    assert again["filtered"] == s["filtered"]


def test_fine_tuning_writes_checkpoints_and_reports_the_held_out_minimum(tiny, tmp_path):
    from cvl.sampling import load_checkpoint
    from experiments.recovery import chosen_step, finetune
    new = ["zorvath", "quilla", "ember", "nyx", "halcyon", "wren"] * 10
    out = finetune(tiny, "lstm", seed=0, train=new, holdout=new[:6], out=tmp_path / "ft", steps=[5, 20, 60],
                   val=NAMES[:8], real_train=NAMES[:40], extra_meta={"arm": "filtered"})
    log = pd.read_csv(out / "log.csv")
    assert log["step"].tolist() == [5, 20, 60]
    assert log["ft_holdout_loss"].iloc[-1] < log["ft_holdout_loss"].iloc[0]      # it learned the new names
    assert log["val_loss"].iloc[-1] > log["val_loss"].iloc[0]                    # and moved off the old ones
    assert chosen_step(out) == int(log.loc[log["ft_holdout_loss"].idxmin(), "step"])
    model = load_checkpoint(out / "step60.pt")
    assert model.meta["step"] == 60 and model.meta["base_step"] == 120 and model.meta["arm"] == "filtered"
    assert abs(model.meta["val_loss"] - model.loss(NAMES[:8])) < 1e-6


def test_best_decoding_setting_is_chosen_by_the_other_seeds():
    from experiments.recovery import best_decoding
    rows = []
    for seed, (cold, warm) in enumerate([(0.9, 0.1), (0.2, 0.6), (0.3, 0.7)]):
        for temp, c in [(0.7, cold), (1.2, warm)]:
            rows.append({"experiment": "B", "arch": "lstm", "run_seed": seed, "run": f"lstm_medium_s{seed}",
                         "checkpoint": f"c{seed}", "temperature": temp, "top_p": 1.0, "creativity_rate_judge": c})
    pick = best_decoding(pd.DataFrame(rows)).set_index("run_seed")["temperature"]
    assert pick[0] == 1.2          # seed 0 alone prefers 0.7; the others prefer 1.2
    assert pick[1] == 0.7 and pick[2] == 0.7


def test_larger_samples_get_their_own_file():
    from scripts.eval_checkpoint import sample_file
    a = sample_file(Path("s"), "run", Path("step50.pt"), 1.0, 1.0, 0, 1000)
    b = sample_file(Path("s"), "run", Path("step50.pt"), 1.0, 1.0, 0, 10000)
    assert a.name == "step50_t1_p1_s0.txt" and b.name == "step50_t1_p1_s0_n10000.txt"


def test_rounds_train_on_fresh_names_and_never_reuse_one(tiny, tmp_path):
    from cvl.sampling import load_checkpoint
    from experiments.rounds import post_train, used_before
    seen = set(NAMES)
    keep = lambda names: [n for n in dict.fromkeys(names) if n not in seen and len(n) >= 3]  # noqa: E731
    out = post_train(tiny, "lstm", seed=0, out=tmp_path / "r", keep=keep, rounds=4, samples=300, steps=5, save=[1, 4],
                     val=NAMES[:8], real_train=NAMES[:40], extra_meta={"arm": "rounds_base"})
    log, per_round = pd.read_csv(out / "log.csv"), pd.read_csv(out / "rounds.csv")
    assert log["step"].tolist() == [5, 20] and log["round"].tolist() == [1, 4]
    assert per_round["round"].tolist() == [1, 2, 3, 4] and (per_round["new"] <= per_round["passed"]).all()
    used = pd.read_csv(out / "used.csv.gz", keep_default_na=False)
    assert used["name"].is_unique and not set(used["name"]) & seen          # a name earns its place once
    assert len(used) == per_round["new"].sum()
    assert used_before(out, 5, steps=5) == set(used[used["round"] == 1]["name"])
    assert used_before(out, 20, steps=5) == set(used["name"])
    model = load_checkpoint(out / "step20.pt")
    assert model.meta["round"] == 4 and model.meta["base_step"] == 120 and model.meta["arm"] == "rounds_base"
    # the control trains on the draws as they come
    raw = post_train(tiny, "lstm", seed=0, out=tmp_path / "u", keep=None, rounds=2, samples=300, steps=5, save=[2],
                     val=NAMES[:8], real_train=NAMES[:40])
    r = pd.read_csv(raw / "rounds.csv")
    assert (r["passed"] == r["drawn"]).all()


def test_each_version_keeps_what_its_rule_says():
    from experiments.rounds import passes
    t = pd.DataFrame({"novel": [True, True, True, False], "gate_ok": [True, True, False, True],
                      "plausibility": [0.2, 0.9, 0.2, 0.2], "splice": [True, False, False, False]})
    assert passes(t, "base").tolist() == [True, True, False, False]
    assert passes(t, "atypical").tolist() == [True, False, False, False]
    assert passes(t, "nosplice").tolist() == [False, True, False, False]


def test_round_two_page_and_result_text_round_trip():
    from scripts.round2 import HEADER, build_page, parse
    html = build_page([(1, "torvus"), (2, "o'yaro"), (3, "kael")], [2])
    assert '"A":[[1,"torvus"],[2,"o\'yaro"],[3,"kael"]],"B":[],"repeats":[2]' in html
    assert f'"{HEADER}"' in html and "name-rating-study-round2" in html and "Part 1 of 2" not in html
    rater, first, again = parse(f"{HEADER}\nrater: vraj\nA,2,4,900\nA,1,5,700\nA2,2,3,650\nA,3,1,400\nEND\n")
    assert rater == "vraj" and first == {2: (4, 900), 1: (5, 700), 3: (1, 400)} and again == {2: (3, 650)}
    with pytest.raises(ValueError):
        parse("CVL-RATINGS v1\nrater: vraj\nEND")          # a first-round result is not a second-round one
    with pytest.raises(ValueError):
        parse(f"{HEADER}\nrater: vraj\nA,1,9,100\nEND")
