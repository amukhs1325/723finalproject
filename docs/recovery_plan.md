# Decoding sweep and recovery: design and predictions

Written 30 November 2026, **before any of these runs existed**. Nothing below was changed
after seeing results; the git history of this file is the record. Results go in
`results/recovery.md`.

## Why the question changed

The proposal asked (1) whether the lowest-loss model is the most creative and (2) whether
post-training can recover creativity that was lost, better than decoding alone.

The two grids answered (1): for both architectures and all three sizes, the lowest-loss
checkpoint is as creative as any checkpoint (about 0.70, held-out gap within ±0.025). What
destroys creativity is training past that point: large models end at 85% to 92% exact copies.

So at the loss minimum there is nothing to recover. Question (2) is split in two.

* **Experiment A, recover.** Start from an overfit model (large, step 40,000). Can
  post-training bring creativity back, and how close does it get to stopping early?
* **Experiment B, improve.** Start from the lowest-loss checkpoint (medium). Pretraining
  never visits a more creative model. Is that because none exists, or because training on
  likelihood does not look for one?

## Design

Both architectures, seeds 0 to 2, so six starting checkpoints per experiment.

| Arm | What it is |
| --- | --- |
| base | the starting checkpoint, sampled at temperature 1 |
| decoding | the same checkpoint at temperature 0.5, 0.7, 0.8, 0.9, 1.1, 1.2, 1.5 and top-p 0.5, 0.7, 0.8, 0.9, 0.95 |
| filtered | fine-tuned on its own samples that are novel and plausible |
| unfiltered | fine-tuned on the same number of its own samples, taken as they come |
| pretraining | the checkpoints the grid already has (for A: the same run's lowest-loss checkpoint, i.e. early stopping) |

**Fine-tuning set.** Sample from the starting checkpoint at temperature 1 (seed 1000 + run
seed, never the evaluation seed) until 10,000 distinct names pass the filter or 200,000
names have been drawn. The filter: novelty tier `novel`, length gate passed, and the
student's probability that the judge would rate the name at or above the cut is at least
0.5. Selection uses the student only, so it makes no judge calls and the judge that grades
the result did not pick the training names. 9,000 names train, 1,000 are held out. The
unfiltered arm takes the same number of raw draws from the same pool, duplicates and copies
included.

**Fine-tuning.** Same loss, Adam, batch 128, gradient clipping at 1, learning rate a
quarter of the pretraining rate (5e-4 for the LSTM, 2.5e-4 for the transformer), no tuning.
Checkpoints at steps 50, 100, 200, 400, 800, 1,600 and 3,200.

**Which fine-tuned checkpoint is reported.** The one with the lowest loss on the 1,000
held-out names of its own fine-tuning set. That rule never looks at creativity or at the
real validation loss. The whole path is drawn in the figure.

**Which decoding setting is reported.** Chosen out of sample, as in the run summary: for
each seed, the setting with the highest mean creativity on the other two seeds.

**Scoring.** As everywhere else: 1,000 names at seed 0, the student on every novel name
and the judge on a random 200, combined into an estimate with a standard error. Real
validation loss is recorded for every fine-tuned checkpoint. For temperature settings the
validation loss of the temperature-adjusted distribution is recorded, which is what makes a
comparison at equal loss possible; top-p gives some validation names zero probability, so
for top-p we record the share of validation names it can still produce instead.

**Guards against a hollow win.** Fine-tuning on names a scorer liked and grading with a
related scorer can inflate the number, and a model can collapse onto a few thousand names
that all count as novel. So for the reported checkpoint of every arm we also record:

* exact copies of the training set, and exact copies of the model's own fine-tuning set;
* distinct creative names in 10,000 samples (not 1,000);
* real validation loss;
* a blind human rating of a sample from the base, best-decoding and filtered models
  (second rating round, with the follow-up ratings in `docs/work_split.md`).

## Predictions

A difference counts as there if it exceeds two standard errors of the three-seed mean, in
both architectures.

| | Prediction |
| --- | --- |
| A1 | Filtered fine-tuning raises creativity above the overfit base, above the unfiltered arm and above the best decoding setting. |
| A2 | It does not beat stopping early: the filtered model is not more creative than the same run's lowest-loss checkpoint. |
| A3 | No temperature or top-p setting brings an overfit model back to within 0.10 of its lowest-loss checkpoint. |
| B1 | Filtered fine-tuning from the lowest-loss checkpoint raises creativity **and** raises real validation loss: a more creative model exists away from the loss minimum. |
| B2 | Unfiltered fine-tuning does not raise creativity. |
| B3 | At the validation loss the filtered model ends at, it is more creative than the temperature curve at that same loss. |
| B4 | The gain in B1 is not a collapse: distinct creative names in 10,000 samples are at least as many as for the base. |

If B1 fails, the plain reading is that the loss minimum is close to the best this model
family can do on this score, and the report says so.

## Cost

About 350 scored settings at up to 200 judge calls each, fewer where samples are mostly
copies: an upper bound of about 70,000 calls, roughly $10 to $12 at the rate the grids paid.
Fine-tuning takes minutes per run on a laptop.

## Not in this pass

Unlikelihood training and DPO (proposal stretch goals), a second selection rule that asks
for originality, and iterating the sample-filter-train loop more than once.
