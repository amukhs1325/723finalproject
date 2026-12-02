# Dividing the rest of the work

**For what is left as of 2 December, per person and with dates, read `docs/next_steps.md`.** This file is the
original plan and its history.

Proposed 2026-11-16. Report due Friday 18 December. Change anything here in review.

**Status, 23 November.** Nothing had landed on `main` since the 15th, so Andre trained and
scored the LSTM grid (G2, G3) to unblock everything downstream of a checkpoint: the decoding
sweep, the recovery experiment, the follow-up ratings and the error analysis can all start
now. The rows below are marked. Still open: the two remaining sets of ratings, the
transformer grid, and Agastya's next task, which the three of us should agree on.

**Status, 24 November.** Agastya merged the LSTM grid and has done the rating app, so only
Vraj's ratings are missing before the scorer can freeze. Andre built, trained and scored the
transformer grid (V1, V2), so both grids are in `results/checkpoints.csv` and V3 and V4 can
run on either architecture. Still open: Vraj's ratings, V3 to V6, and what Agastya and Vraj
pick up now that the model code is written.

**Status, 1 December.** Nothing else had landed, so Andre built and ran the decoding sweep
(V3) and the post-training experiment (V4): design and predictions in `docs/recovery_plan.md`,
results in `results/recovery.md`. It starts from the lowest-loss checkpoints only; an earlier
branch that started from overfit models was dropped. Post-training raises creativity from
about 0.70 to 0.78 to 0.84 (and roughly doubles the two originality versions) while
validation loss rises from 2.4 to 3.0 or more. The by-architecture figure (A3) is drawn and
the error-analysis sheet (A5) is ready to label. Still open, and none of it is code: Vraj's
ratings and the freeze, a rating round on names from the post-trained models (the judge is
the only thing that has graded them), labeling the 150 names, related work, and the report.
V5 (unlikelihood or DPO) is cut.

The idea is that nobody waits on anybody. We agree on a small interface once, then each
model has its own training script, and the scorer reads whatever checkpoints exist.

## Who owns what

| Owner | Area | Files |
| --- | --- | --- |
| Andre | Scoring, human study, results, error analysis, LSTM grid | `cvl/scorer.py`, `cvl/novelty.py`, `cvl/judge.py`, `scripts/eval_checkpoint.py`, `scripts/human_tasks.py`, `models/lstm.py`, `training/train_lstm.py`, `results/` |
| Agastya | Shared interface, data pipeline, bigram baseline | `cvl/data.py`, `cvl/ngram.py`, `cvl/sampling.py` (LSTM files were written by Andre, see status) |
| Vraj | Transformer runs, decoding baseline, recovery | `models/transformer.py`, `training/train_transformer.py`, `experiments/decoding.py`, `experiments/recovery.py` |

The report asks which files each of us wrote, so keep ownership as listed.

## Tasks

**Andre**

| | Task | Needs |
| --- | --- | --- |
| A1 | Scorer v2, rating app and sheets, checkpoint evaluation | done in this PR |
| A2 | Freeze the scorer: calibrate the judge on our ratings, run the acceptance test, then `python scripts/regenerate.py --fill-judge` to rebuild every table and figure at the frozen cut | ratings from all three of us |
| A3 | Figure script that redraws everything from `results/checkpoints.csv`: loss and creativity vs. step, tier shares vs. step | per-run and by-size figures done (`scripts/make_figures.py`, `results/figures/grid_lstm.png`), run summary done (`scripts/summarize_runs.py`); by-architecture figure done (`results/figures/architectures.png`) |
| A3b | Judge with soft ratings, distilled student, corrected estimate, reference LSTM fixture | done, see `docs/judge_and_student.md` |
| A4 | Follow-up ratings: names from an early, a lowest-loss and an overfit checkpoint, plus the best-decoding and post-trained models, to check the judge transfers to real model output and that the post-training gain is one a person sees | **page is up**: https://bloohunnits.github.io/723finalproject/round2/ (`outputs/human_study/ROUND2.md`); all three rate |
| A5 | Error analysis: hand-label 150 generated names (good, variant, fragment, gibberish, real, other) | **sheet ready**: `outputs/error_analysis/sheet.csv`, then `python scripts/error_sheet.py analyze` |

**Agastya**

| | Task | Needs |
| --- | --- | --- |
| G1 | Interface PR (below). Give Andre and Vraj write access to the repo. | nothing |
| G2 | `models/lstm.py` and its training script. One medium run first, checkpoints log-spaced, trained well past the validation-loss minimum. | **done by Andre, 23 Nov** |
| G3 | Full LSTM grid: 3 sizes × 3 seeds | **done by Andre, 23 Nov**: 9 runs, 252 checkpoints scored in `results/checkpoints.csv` |
| G4 | Optional: MLP with a fixed context window on the same script, to keep the proposal's model ladder | G2 |

**Vraj**

| | Task | Needs |
| --- | --- | --- |
| V1 | `models/transformer.py` with its own training script, sizes matched to the LSTM parameter counts (25,321 / 99,967 / 400,325). One medium run first. `training/train_lstm.py` is a template: same checkpoint steps, same layout. | **done by Andre, 24 Nov**: 24,989 / 99,029 / 401,249 parameters |
| V2 | Full transformer grid: 3 sizes × 3 seeds | **done by Andre, 24 Nov**: 9 runs, 252 checkpoints scored in `results/checkpoints.csv` |
| V3 | Generalize the bigram decoding sweep to any checkpoint. Run it on the lowest-loss LSTM and transformer. | **done by Andre, 30 Nov**: `experiments/decoding.py`, 6 starting checkpoints × 13 settings in `results/decoding.csv` |
| V4 | Rejection-sampling fine-tuning: sample from the lowest-loss checkpoint, keep the names scored creative, fine-tune, compare with the best decoding setting at matched validation loss | **done by Andre, 1 Dec**: `experiments/rounds.py` and `experiments/recovery.py`, from the lowest-loss checkpoints, under three versions of creativity, results in `results/recovery.md` |
| V5 | Stretch: one more recovery method (unlikelihood or DPO) | **cut**; goes in "proposed vs. accomplished" |
| V6 | Overleaf and the related-work list. The report needs 10 citations; the proposal has 5. Everyone sends two. | nothing |

**Everyone**

* Do the rating app (about 15 minutes): see `outputs/human_study/INSTRUCTIONS.md`.
* Write your own report sections (see below).

## How the report gets written

The course does not allow AI-generated or AI-edited text in the report, checks it with Pangram,
and will not grade a report that does not read as human-written. So:

1. For each section we start from a bullet outline generated with Claude from the project
   context: the facts, numbers, figures and tables the section has to cover, and in what order.
   The bullets are fragments, not sentences.
2. The owner of the section writes it from that outline in their own words. Every sentence in
   Overleaf is typed by one of us.
3. Outline bullets are never pasted into the document, and nothing is sent back to an AI to be
   reworded. Feedback on a draft (what is unclear, missing or wrong) is fine; the rewrite is ours.
4. Lists that appear in the report itself, such as "proposed vs. accomplished", are report text
   and are ours to write too.
5. AI use for code, experiments, figures and outlines goes in the AI Disclosure section.

## The interface to agree on (G1)

```
cvl/vocab.py      SYMBOLS = ["$", "'", "-", "a".."z"]   # 29 outputs, "$" ends a name
                  BOS id = 29 (input only) · encode(name) · decode(ids)

every model       forward(ids) -> logits over the 29 outputs
                  val loss in nats per symbol, end marker counted

checkpoints/{arch}_{size}_s{seed}/step{N}.pt   # state_dict, config, step, val_loss
checkpoints/{arch}_{size}_s{seed}/log.csv      # step, train_loss, val_loss

cvl/sampling.py   load_checkpoint() opens .pt and returns a model with
                  symbols, next_probs(context) and meta = {"step", "val_loss"}
                  (that is all scripts/eval_checkpoint.py needs)

sizes             small ≈ 25k · medium ≈ 100k · large ≈ 400k parameters, matched across architectures
seeds             0, 1, 2
```

Each model keeps its own training loop. A loop is about forty lines; sharing one would make
the transformer wait on the LSTM. Weights stay out of git. Result CSVs and figures go in.

## Dates

| By | What is true | Who |
| --- | --- | --- |
| Tue 17 Nov | Interface PR merged. Everyone can push. | Agastya |
| Thu 19 Nov | **Sync 1.** One LSTM run and one transformer run through `eval_checkpoint.py`: the first real figure. | all |
| Sun 22 Nov | Ratings in from all three. Judge calibrated, scorer frozen. | all, then Andre |
| Wed 25 Nov | **Sync 2.** Both grids trained and scored. Decoding sweep done on neural checkpoints. | all |
| Tue 1 Dec | Recovery results. Error analysis labeled. Results frozen. | Vraj, Andre |
| 2 to 9 Dec | HW2 due on the 2nd, Exam 2 on the 9th. Draft your own sections in the gaps. | all |
| Wed 16 Dec | Full 8-page draft. Pangram check on the PDF and on pasted text. | all |
| Fri 18 Dec | PDF to Gradescope. Public repo link emailed to the course staff. | all |

## Cut from the proposal, to list in the report

The report has a required "proposed vs. accomplished" section. As things stand these are out,
each needs a one-line reason there: the town-name dataset, the MLP (unless G4 happens),
unlikelihood training and DPO (unless V5 happens).

## One trap

Fine-tuning on names the scorer liked and then grading with the same scorer is circular. The
recovered model also gets a small human-rated sample.
