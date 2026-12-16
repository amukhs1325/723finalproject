# Creativity vs. Loss

CMSC 723 (Fall 2026) final project by Andre Atkins, Agastya Mukherjee and Vraj Patel.

**Question:** is the language model with the lowest loss also the most creative? We train
small character-level models on fantasy character names, score each training checkpoint for
creativity (names that are new and still sound like real names), and compare where creativity
peaks with where validation loss bottoms out.

**Status:** data, shared sampling code and the bigram baseline are done. The creativity scorer
is at v2 (novelty views, length gate, cached LLM judge with a distilled local student) and
**frozen on 13 December 2026** from the ratings of all three of us (judge cut 3.0, acceptance
test passed on the held-out half; see Human study below and `outputs/human_study/analysis.json`). Design and evidence are in `docs/evaluation_plan.md` and
`docs/judge_and_student.md`. Both model grids are trained and scored: LSTM and transformer,
3 sizes × 3 seeds each, 504 checkpoints in `results/checkpoints.csv`, summarized in
`results/summary.md` and drawn in `results/figures/grid_lstm.png` and `grid_transformer.png`
(see LSTM runs and Transformer runs below). Those numbers were regenerated at the frozen cut with `python scripts/regenerate.py`; the cut
equals the provisional one, so none of them moved. The decoding sweep and the
post-training experiment are done too (see Post-training from the lowest-loss checkpoint below,
`results/recovery.md`). Still
open: the third set of ratings and the freeze, the second rating round (page is up, see
`outputs/human_study/ROUND2.md`), the hand-labeled error
analysis (`outputs/error_analysis/sheet.csv`) and the report. **What each of us still has to do
is in `docs/next_steps.md`.** The original plan is in `docs/work_split.md`.

This repo prepares the fantasy-name data and scores generated names for creativity.
Pretraining and post-training code plug into two calls:

```python
from cvl.data import load_split
from cvl.scorer import score, score_table

train = load_split("train")      # list[str], also "val", "test"
result = score(samples)          # samples: list[str] of generated names
# {'n', 'creativity_rate', 'diversity', 'novelty', 'plausibility', 'novel_rate',
#  'plausible_rate', 'copy_rate', 'heldout_hit_rate', 'mean_length',
#  'respelling_rate', 'near_copy_rate', 'derived_rate', 'famous_rate', 'gate_fail_rate',
#  'splice_rate_among_novel', 'plausible_rate_given_novel', 'mean_judge_rating',
#  'creativity_rate_ngram', 'plausibility_mode'}
table = score_table(samples)     # one row per sample: tier, nearest training names, judge rating
```

Scoring a whole run (one row per checkpoint in `results/checkpoints.csv`):

```bash
python scripts/eval_checkpoint.py checkpoints/<run dir>/ [--fill-judge]
python scripts/make_figures.py                      # one three-panel figure per run
```

`eval_checkpoint.py` opens any checkpoint that `cvl.sampling.load_checkpoint` knows. A model needs
`symbols`, `next_probs(context)` and, to have its loss and step recorded, `meta = {"step": ...,
"val_loss": ...}`. `cvl/reference_lm.py` is a worked example of that interface.

Samples can include a trailing newline or `$` end marker; the scorer strips them.

## Sampling (shared by every model)

```python
from cvl.sampling import sample, adjust
names = sample("checkpoints/bigram.json", n=1000, temperature=1.0, top_p=1.0, seed=0)
```

A model works with `sample` if it exposes `symbols` (output symbols including the end
marker `$`) and `next_probs(context) -> probabilities over symbols`. Neural models can wrap
themselves in those two, or write a faster batched sampler that calls `adjust(probs,
temperature, top_p)` so decoding is identical across models. Add new checkpoint formats in
`load_checkpoint`. Report validation loss in **nats per symbol, counting the end marker**,
to match `CharNGram.val_loss`.

## Bigram baseline (E1)

```bash
python scripts/run_bigram_baseline.py   # under a minute with RapidFuzz, about 15 without
```

Trains a Witten-Bell character bigram on train (`checkpoints/bigram.json`) and runs the
decoding sweep on it: temperature 0.5 to 1.5 and top-p 0.5 to 0.95, 3 seeds × 1,000 names
each. Results in `outputs/baseline/`.

## LSTM runs

```bash
python training/train_lstm.py --size small medium large --seed 0 1 2   # the grid: 9 runs
python scripts/eval_checkpoint.py checkpoints/lstm_medium_s0/ --fill-judge   # score one run
python scripts/make_figures.py        # a figure per run, plus results/figures/grid_lstm.png
python scripts/summarize_runs.py      # results/summary.md and summary.csv
```

`models/lstm.py` is one LSTM layer over 32-dimensional character embeddings. Only the hidden
width changes with size: 60, 138 and 296 units give 25,321, 99,967 and 400,325 parameters.
Every run uses the same recipe (Adam at 2e-3, batches of 128 names, no dropout or weight
decay) and saves the same 28 log-spaced checkpoints from step 50 to step 40,000, about 410
passes over the training names. That is far past the lowest validation loss on purpose, so
each run has undertrained, lowest-loss and overfit checkpoints. With all nine running at once
on a laptop CPU, a small run took 6 minutes, a medium one 13, and a large one close to 3 hours.
Weights are written to `checkpoints/lstm_{size}_s{seed}/` and are not committed. The scored
table, the samples and the figures are.

`scripts/summarize_runs.py` compares creativity at each run's lowest-loss checkpoint with
creativity at the step the *other* seeds of that size say is most creative. Choosing the step
from other seeds matters: the highest of 28 noisy numbers overstates the peak, so a run never
picks its own.

What the nine runs show (frozen scorer):

| | small | medium | large |
| --- | --- | --- | --- |
| lowest validation loss (mean of 3 seeds) | 2.366 | 2.363 | 2.365 |
| reached at step (median) | 1,601 | 976 | 464 |
| creativity rate at that checkpoint | 0.719 | 0.700 | 0.692 |
| held-out gap to the most creative step | +0.005 ± 0.018 | −0.012 ± 0.017 | −0.008 ± 0.018 |
| exact copies at lowest loss → at step 40,000 | 3% → 11% | 4% → 66% | 4% → 92% |

* All three sizes reach the same validation loss; a bigger model gets there sooner and
  overfits harder afterwards.
* Creativity climbs while the model is undertrained (names stop being gibberish), sits on a
  plateau around the loss minimum, and falls once the model starts reciting training names.
* The lowest-loss checkpoint is on the plateau for every size. The held-out gap is within one
  standard error of zero, so for these LSTMs sampled at temperature 1 the lowest-loss
  checkpoint is as creative as any other, to within about a point.
* Past the minimum the two measures part ways in size, not direction: the large model's
  creativity rate drops from 0.69 to 0.05 while almost every sample becomes an exact copy.

### Does that depend on how creativity is defined?

`python scripts/sensitivity.py` rescores the same samples under eight definitions that were
fixed before looking, and reports all of them in `results/sensitivity.md`
(`results/figures/sensitivity_lstm.png`). It makes no API calls.

* **A stricter judge cut (3.5 or 4) or the 3-gram instead of the judge** does not change the
  picture: the lowest-loss checkpoint stays on the plateau.
* **Asking for more originality does, for two of the three ways we asked.** Requiring the name
  not to be a splice of two training names, or to be plausible to the judge while atypical
  under the 3-gram, moves the best checkpoint *before* the loss minimum for all three sizes,
  with a positive held-out gap in all six cells (up to +0.050 ± 0.018, large, no splices).
  Requiring the name to be far from every training name gave +0.042 ± 0.017 for the large
  model at the one bar tried here, but that did not survive the check below.
* **The score is not loss in disguise.** At the same validation loss, a slightly overfit
  checkpoint is more creative than an undertrained one (0.68 against 0.48 for the small model
  at 0.2 nats above its minimum; `results/figures/loss_vs_creativity_lstm.png`).
* **The judge is not the 3-gram again.** Over 38,355 names their ratings correlate at 0.64 and
  the two pass/fail rules disagree on one name in five. The judge also prefers names closer
  to the training set (−0.49), so plausibility and novelty pull against each other name by name.

These definitions were tried after seeing the base result, so they are a robustness check, not
a new headline. The clean test was the transformer grid. The prediction that creativity which
excludes splices, or asks for atypical names, peaks before the loss minimum was written down
here before that grid was trained (commit 489e0e2, narrowed to these two definitions in
84ae1be). It held for one transformer size out of three: see Transformer runs below.

### Is distance from the training names the missing piece?

The base score uses spelling distance only as a low pass/fail bar (1/6 of the letters, which
93% of real held-out names clear). `python scripts/originality_dial.py` raises that bar in
seven steps, and also tries a graded score in which each creative name counts by its distance
(`results/originality.md`, `results/figures/originality_dial_lstm.png`). No API calls.

* **Raising the bar does not open a steady gap.** Small: no gain at any bar. Medium: nothing
  until +0.021 ± 0.013 at 2/5. Large: +0.029, +0.034, 0.000, +0.042, +0.002 at 1/5, 1/4, 2/7,
  1/3, 2/5. The bar that half of real held-out names clear (2/7) gives 0.00 for every size.
* **The graded score shows no gap at all** (−0.003, −0.007, +0.003, each ± 0.009).
* **The best step does drift earlier** as the bar rises, but the curves are flat enough near
  the top that stopping there gains nothing we can measure with three seeds.

So spelling distance alone is not what separates the most creative checkpoint from the
lowest-loss one. The +0.042 at 1/3 above was one bar out of seven.

## Transformer runs

```bash
python training/train_transformer.py --size small medium large --seed 0 1 2   # 9 runs
python scripts/eval_checkpoint.py checkpoints/transformer_medium_s0/ --fill-judge
python scripts/make_figures.py              # adds results/figures/grid_transformer.png
python scripts/summarize_runs.py            # both architectures in results/summary.md
python scripts/sensitivity.py transformer   # results/sensitivity_transformer.md
```

`models/transformer.py` is a decoder-only transformer: pre-norm blocks, learned positions,
a 4× GELU feed-forward layer, causal attention. Sizes are matched to the LSTM's parameter
counts to within 2%:

| | layers | width | heads | parameters | LSTM of the same size |
| --- | --- | --- | --- | --- | --- |
| small | 2 | 30 | 2 | 24,989 | 25,321 |
| medium | 4 | 44 | 4 | 99,029 | 99,967 |
| large | 4 | 90 | 6 | 401,249 | 400,325 |

It trains in the LSTM's loop (`train_run` in `training/train_lstm.py`): same batches in the
same order for a given seed, same 28 checkpoint steps, no dropout or weight decay. The one
setting chosen separately is the learning rate, 1e-3 against the LSTM's 2e-3. It was picked
from 4,000-step pilots on validation loss alone, before any transformer sample was scored
(table in `training/train_transformer.py`). With nine runs at once, one CPU thread each, a
small run took 20 minutes, a medium one an hour and a large one close to 5 hours.

| | small | medium | large |
| --- | --- | --- | --- |
| lowest validation loss (mean of 3 seeds) | 2.397 | 2.394 | 2.397 |
| reached at step (median) | 2,626 | 762 | 464 |
| creativity rate at that checkpoint | 0.710 | 0.717 | 0.710 |
| held-out gap to the most creative step | −0.011 ± 0.018 | +0.010 ± 0.017 | −0.025 ± 0.018 |
| exact copies at lowest loss → at step 40,000 | 4% → 8% | 4% → 60% | 4% → 88% |

* **Same shape as the LSTM.** Creativity rises, sits on a plateau around the loss minimum and
  falls as the model starts reciting. No size shows a positive gap beyond one standard error.
* **Across architectures, lower loss did not mean more creative.** The LSTM reaches a lower
  validation loss at every size (about 2.365 against 2.396, far more than the spread between
  seeds), and its creativity rate at the lowest-loss checkpoint is 0.719 / 0.700 /
  0.692 against the transformer's 0.710 / 0.717 / 0.710. Each of those has a standard error
  near 0.012, so the two are level.

**The pre-registered prediction mostly failed.** It said that the two originality-demanding
definitions would peak before the loss minimum. Held-out gaps on the transformer:

| | small | medium | large |
| --- | --- | --- | --- |
| not a splice | +0.033 ± 0.018 | −0.024 ± 0.015 | −0.029 ± 0.018 |
| plausible but atypical | +0.054 ± 0.019 | −0.008 ± 0.015 | −0.014 ± 0.019 |
| same rows on the LSTM | | | |
| not a splice | +0.025 ± 0.018 | +0.018 ± 0.018 | +0.050 ± 0.018 |
| plausible but atypical | +0.032 ± 0.019 | +0.026 ± 0.018 | +0.028 ± 0.018 |

The small transformer agrees with the LSTM. The medium and large ones do not: stopping where
the other seeds say is best gives the same rate or a lower one than stopping at the lowest
loss. So the early peak under these two definitions is positive in 8 of 12 cells and is not a
finding that carries across architectures. The other results do carry over: stricter judge
cuts and the 3-gram change nothing, and at equal validation loss the overfit side is more
creative than the undertrained side (0.67 against 0.42 for the small model at 0.2 nats above
its minimum). "Far from training", which the first wording of the prediction also covered,
shows no gap either (−0.023, +0.008, −0.024). All eight definitions are in
`results/sensitivity_transformer.md`.

## Post-training from the lowest-loss checkpoint

```bash
python experiments/decoding.py           # temperature and top-p on the 6 starting checkpoints -> results/decoding.csv
python experiments/rounds.py train       # 24 runs: fresh samples every round, 64 rounds (no judge calls)
python experiments/recovery.py score     # score every post-trained checkpoint -> results/recovery.csv
python experiments/recovery.py big       # 10,000 names from each reported checkpoint
python experiments/recovery.py measures  # all three versions of creativity, with and without trained-on names
python scripts/summarize_recovery.py     # results/recovery.md and results/figures/recovery_plane.png
```

During pretraining nothing beats the lowest-loss checkpoint. Creativity is measured without
reference to the loss, so it can be optimized directly: **starting from the lowest-loss model,
how much can post-training raise creativity, and what does it cost in validation loss?**
Design and predictions are in `docs/recovery_plan.md`, committed before the runs.

A run starts from the lowest-loss checkpoint of a medium model (both architectures, seeds 0
to 2) and lasts 64 rounds. Each round draws 5,000 names from the model as it is now, keeps the
ones that pass a filter and that no earlier round trained on, and trains 50 steps on them.
The filter uses the local student, so the judge that grades the result picked none of the
training names. Three versions of creativity each get their own arm, and every checkpoint is
scored under all three; a fourth arm trains on unfiltered draws.

| creativity under each version, mean of 3 seeds | LSTM, lowest loss | LSTM, after 64 rounds | transformer, lowest loss | transformer, after 64 rounds |
| --- | --- | --- | --- | --- |
| base (novel, judge accepts) | 0.700 | 0.837 | 0.717 | 0.783 |
| plausible but atypical | 0.361 | 0.704 | 0.407 | 0.667 |
| not a splice | 0.416 | 0.705 | 0.451 | 0.652 |
| validation loss (base arm) | 2.363 | 3.023 | 2.394 | 3.125 |

Each "after" number is the arm trained for that version; standard errors of the gains are
0.018 to 0.022.

![creativity against validation loss, three versions](results/figures/recovery_plane.png)

* **Post-training raises creativity well above anything pretraining visits, and it does so by
  leaving the loss minimum.** Base: +0.137 (LSTM) and +0.066 (transformer). The two
  originality versions roughly double: +0.343 and +0.260 for atypical, +0.289 and +0.201 for
  no splice. Validation loss rises from about 2.4 to 3.0 (base arm) and 3.6 (the other two).
* **Most of the gain comes early.** The base version is near its ceiling after 4 to 8 rounds
  (validation loss 2.4 to 2.5), and further rounds mostly add loss.
* **The filter is what does it.** The unfiltered arm falls to 0.62 and 0.59, and a third of
  its samples repeat names it trained on.
* **It is not reciting.** Exact copies of training names drop to zero, 2% of samples repeat a
  name the run trained on, the gain is almost unchanged when those are not counted, and the
  base arm gives 8,238 and 7,956 distinct creative names in 10,000 samples against 6,962 and
  6,980 at the start.
* **Predictions:** R1 (gain with higher loss), R3 (unfiltered does not gain) and R4 (the gain
  survives the guards) held for all three versions. R2 failed: the transformer's 0.783 only
  ties top-p 0.9 (0.777). R5 failed: fresh samples beat the first pass at step 3,200 by a
  clear margin for the LSTM only.

**Two cautions before reading this as "more creative names".**

* **The student is being played.** By the student's own count the base arm reaches 0.94; the
  judge says 0.84 and 0.78. The gap between the two grew from 0.06 to 0.10 and 0.16.
* **The names change character.** Mean length goes from 6.3 letters to about 8 (base), 7.2
  (atypical) and 9.3 to 10.1 (no splice), and the two originality arms lean on apostrophes and
  hyphens: `kah'gi'aa`, `toa'utu`, `zomu'-udea`, `al-oy-asa`. That is the cheapest way to be
  atypical under a 3-gram and to dodge the splice check, and the judge still passes many of
  them. Whether people would is not known: no human has rated these names yet.

The first pass (one round on a fixed set of each model's own samples, reported at the lowest
held-out loss) moved little: 0.749 and 0.736. Top-p 0.9 to 0.95 reaches 0.749 and 0.777 with
no training, and can then no longer produce a third to a half of the real held-out names. All
tables are in `results/recovery.md`.

**Standard errors, corrected 30 November.** Earlier tables gave only the error from judging 200
names per checkpoint and left out the error of drawing 1,000 names. Every table here now
includes both (`total_se` in `scripts/summarize_runs.py`). Gap errors went from about 0.013 to
about 0.018. No conclusion changed; the post-hoc originality results in pretraining are weaker
than first stated (largest is 2.9 standard errors, not 4).

## Setup

```bash
pip install -r requirements.txt   # numpy, pandas, matplotlib, sentence-transformers; rapidfuzz optional
python scripts/prepare_data.py    # data/processed/{train,val,test}.txt + meta.json
python -m pytest tests            # 50 tests
```

`scorer_config.json` is already committed (version 2). **Do not rerun `scripts/calibrate.py`**:
the deterministic thresholds are set. The one remaining change is the judge's cut, written by
`scripts/human_tasks.py analyze --freeze` after we have all rated. After that the scorer is
frozen for the whole project.

The first scoring run downloads the embedding model (about 90 MB) from Hugging Face. No API key
is needed to score, train or run tests. `OPENAI_API_KEY` is only needed to judge names that are
not in `judge_cache.csv` yet (`--fill-judge`).

Install RapidFuzz on Colab (`pip install rapidfuzz`). Without it, novelty uses a NumPy
fallback that gives identical numbers but takes about 10 seconds per 1,000 names.

## Data

Janelle Shane's crowdsourced D&D character names (`data/raw/DnD_characters_May2018.txt`),
20,887 entries, from [janelleshane/DnD-characters](https://github.com/janelleshane/DnD-characters).
All credit for the raw data goes to its author and the players who submitted names.

| Step | Result |
| --- | --- |
| Unit | Given name (first word), titles like "sir" and "captain" removed |
| Cleaning | Accents to plain letters, lowercase, a to z plus `'` and `-`, length 2 to 15 |
| Kept | 20,785 entries, 15,483 unique names |
| Split (seed 723) | train 12,386 · val 1,548 · test 1,549, no name in two splits |
| Vocabulary | 28 characters, mean length 6.3 |

`python scripts/prepare_data.py --unit full` keeps full names instead.
`DnD_character_raw_output.txt` is char-RNN output from the dataset author. It is **not**
training data; it is only used to test the scorer.

## Scorer (v2)

A sample is creative if it is **novel and plausible**. Full reasoning in `docs/evaluation_plan.md`.

**Novelty** is four deterministic lookups against the training set. `tier` is the first that applies:

| Tier | Rule | Example |
| --- | --- | --- |
| copy | exact training name | `thorin` |
| respelling | same sound key as a training name (`cvl.novelty.sound_key`) | `khris` → `chris` |
| near_copy | normalized Levenshtein similarity above 5/6 | `magnuss` → `magnus` |
| derived | embedding cosine to nearest training name at or above 0.875 (`all-MiniLM-L6-v2`) | `eldrath` → `eldra` |
| famous | on `data/external/famous_fantasy_names.txt` and not in train | `aragorn` |
| novel | none of the above | 83% of real validation names |

**Plausibility**, for novel names only: length 3 to 15, then either the reference 3-gram
percentile (`plausibility_mode: "ngram"`, the current setting) or the cached LLM judge
(`"judge"`, `cvl/judge.py`, one name per call, temperature 0, ratings in `judge_cache.csv`).
The judge becomes the setting only if it passes the acceptance test against our own ratings
(`scripts/human_tasks.py analyze --freeze`). `creativity_rate_ngram` is always reported.

**Judge, student, estimate.** The judge returns a probability for each rating 1 to 5 and we use
the expected value. Judging every sample of every checkpoint would be hundreds of thousands of
API calls, so a small local model, the student (`student.pt`), is trained to copy the judge.
The student alone over-rates names by 6 to 13 points, by an amount that changes with training
step, so it is never reported by itself. `eval_checkpoint.py` has the student score every novel
name, sends a random 200 to the judge, and uses those 200 to remove the student's error. The
result is `creativity_rate_judge` with a standard error. Full explanation and measurements:
`docs/judge_and_student.md`.

| Batch measure | Definition |
| --- | --- |
| creativity_rate | unique creative names / total samples (**headline number**) |
| diversity | unique names / total samples |
| copy_rate, respelling_rate, near_copy_rate, derived_rate, famous_rate, novel_rate | share of samples in each tier |
| gate_fail_rate | share of samples outside 3 to 15 letters |
| heldout_hit_rate | share of samples exactly matching a val or test name |

How the deterministic settings were chosen (`scripts/calibrate.py`, from real validation names,
before any model output):

* **n-gram order 3**: lowest validation perplexity among orders 2 to 6 (11.9; order 4 was 12.05).
* **n-gram plausibility at least 0.10**: the 10th percentile of real validation names.
* **spelling novelty at least 1/6**: 90% of real validation names clear it.
* **meaning cosine below 0.875**: 95% of real validation names are below it.

## Sanity check (`python scripts/sanity_check.py`, about 1 minute with RapidFuzz)

Frozen scorer (judge as the plausibility signal, cut 3.0). The creativity rate is estimated
from a judged sample, so it is not a multiple of 1/1,000.

| 1,000 names from | creativity rate | novel rate | copy rate | diversity |
| --- | --- | --- | --- | --- |
| real held-out names | 0.736 | 0.830 | 0.000 | 1.000 |
| char-RNN output | 0.586 | 0.670 | 0.183 | 0.952 |
| bigram model | 0.271 | 0.805 | 0.055 | 0.830 |
| shuffled letters of real names | 0.307 | 0.974 | 0.003 | 1.000 |
| one-letter edits of training names | 0.226 | 0.420 | 0.020 | 1.000 |
| random strings | 0.045 | 0.993 | 0.001 | 1.000 |
| 20 names repeated | 0.020 | 1.000 | 0.000 | 0.020 |
| copied training names | 0.000 | 0.000 | 1.000 | 1.000 |

Known limits:

* The spelling view cannot flag a one-letter change in a name of six letters or fewer, and it
  should not: every real 3-letter validation name is one edit from a training name. For short
  names the copy, sound and meaning views carry novelty.
* The 3-gram is trained on the same split as the models, so it rewards what validation loss
  rewards. In `outputs/ngram_order_sweep.csv` creativity peaks next to the loss minimum. It
  also rates repeated letters ("aaaaaa") as plausible and gives shuffled letters 0.24. This is
  why the judge exists, and why the 3-gram number is kept only as a side column after the freeze.
* The meaning view is used only at the high end. For nonsense strings the cosine carries no
  information.

## Figures

```python
from cvl.plots import plot_training_curve, plot_plane
plot_training_curve(df, "fig1.png")   # df columns: step, val_loss, creativity_rate
plot_plane(df, "fig2.png", label_col="step")
```

`outputs/ngram_order_sweep.png` is a plumbing test of Fig. 1 using n-gram order in place of
training step. It is not a result.

## Human study

Plausibility is the only part of the score that is a judgment call, so it is grounded on our own
ratings. Each of us rates the same items, blind, in about 15 minutes.

**To rate:** open https://bloohunnits.github.io/723finalproject/ on your phone or laptop, tap
through it, and send Andre the block of text it shows at the end. It is an ordinary web page: no
account, no install. The page is `outputs/human_study/rating_app.html`, served from the
`gh-pages` branch of Andre's fork. Full instructions are in `outputs/human_study/INSTRUCTIONS.md`.

| Part | Items | Question | Used for |
| --- | --- | --- | --- |
| 1 | 120 names, rated 1 to 5 | could this be a fantasy character's given name? | half set the judge's cut, half test the judge |
| 2 | 60 pairs, same or different | is the first name just a variant of the second? | checking that the novelty tiers flag what a person would call the same name |

What the app does that a spreadsheet does not: each rater gets their own random order, ten names
are shown a second time at least 40 items later (to measure how consistent each rater is with
themselves), and the time spent on each item is recorded. The app holds only ids and names. Where
a name came from is in the key files, which are not in the repo.

**To analyze** (Andre):

```bash
python scripts/human_tasks.py import ratings_from_vraj.txt      # once per rater
python scripts/human_tasks.py analyze --fill-judge --freeze
```

After the freeze, `python scripts/regenerate.py --fill-judge` rebuilds every table and figure at the
frozen cut from the saved samples (no weights needed; `--list` shows the steps).

`import` turns a pasted result into `rater_<name>_A.csv`, `_B.csv` and `_repeats.csv`, and refuses
an incomplete one. `analyze` reports agreement between raters, picks the judge's cut on the
calibration half, runs the acceptance test on the test half, and with `--freeze` writes the result
into `scorer_config.json`. `--fill-judge` sends the 120 Part 1 names to the judge (120 small API
calls, needs `OPENAI_API_KEY`). `make` regenerates the sheets and keys deterministically.

## Layout

```
cvl/data.py        cleaning, splitting, load_split
cvl/ngram.py       reference character n-gram
cvl/novelty.py     novelty views: spelling, sound, meaning, splice
cvl/judge.py       LLM judge: soft ratings, on-disk cache (judge_cache.csv)
cvl/student.py     the judge's local copy (student.pt)
cvl/estimate.py    student on all names + judge on a sample -> unbiased plausibility share
cvl/reference_lm.py  small LSTM fixture for building the scorer; not a project model
cvl/agreement.py   Krippendorff's alpha, Cohen's kappa
cvl/scorer.py      score, score_table
cvl/plots.py       Fig. 1 and Fig. 2 helpers
models/lstm.py     the project's LSTM in three sizes (25k, 100k, 400k parameters)
models/transformer.py   decoder-only transformer in the same three sizes
training/train_lstm.py   trains one run or the whole grid, log-spaced checkpoints; its train_run
                   loop is shared by training/train_transformer.py
scripts/           prepare_data, calibrate, sanity_check, human_tasks, eval_checkpoint, make_figures,
                   summarize_runs, sensitivity, originality_dial, judge_pool, train_student, train_reference_lstm,
                   summarize_recovery, error_sheet, round2 (second rating round),
                   regenerate (rebuild every table and figure, e.g. after the scorer freezes)
experiments/       bases.py (starting checkpoints), decoding.py (temperature and top-p sweep),
                   rounds.py (post-training on fresh filtered samples), recovery.py (first pass, scoring)
results/           checkpoints.csv (one row per scored checkpoint), summary.md, figures/, samples/,
                   pool/ (names sent to the judge), student/ (student vs. judge), reference/ (fixture run)
tests/             unit tests
docs/              evaluation_plan.md (scorer design), judge_and_student.md (plausibility pipeline),
                   recovery_plan.md (post-training: design and predictions), work_split.md,
                   next_steps.md (what is left, per person, with dates),
                   report_outline.md (fragments for each report section; we write the sentences)
```
