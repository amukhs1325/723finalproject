# Post-training from the lowest-loss checkpoint: design and predictions

The question: **starting from the lowest-loss model, how much can post-training raise
creativity, and what does it cost in validation loss?**

Creativity is measured without reference to the loss, so it can be optimized directly. The
two grids showed that during pretraining nothing beats the lowest-loss checkpoint (about
0.70 for every size and both architectures). This asks whether that is a ceiling, or only
where likelihood training stops looking.

## History of this file

* **30 November.** First version, written before any run. It had two experiments: one from
  overfit checkpoints ("A") and one from the lowest-loss checkpoints ("B"), each with a
  decoding sweep and one round of fine-tuning on a fixed set of 9,000 of the model's own
  samples.
* **1 December.** The overfit experiment is dropped: there is nothing to recover at the loss
  minimum, and bringing back a model we overtrained on purpose is not our question. Its runs
  and results are in the git history at commit 53ebec7 and are not used anywhere. The
  first pass from the lowest-loss checkpoints is kept and reported as what it was, a cautious
  single round (next section). The section after it is new and was written **before** the
  runs it describes.

## First pass (done 30 November): one round on a fixed set

From the lowest-loss checkpoint of each medium run, both architectures, seeds 0 to 2:
sample until 10,000 names pass the filter (novel, inside the length gate, student expects the
judge to accept), fine-tune on 9,000 of them at a quarter of the pretraining learning rate,
and report the checkpoint with the lowest loss on the other 1,000. A second arm fine-tuned on
the same number of unfiltered samples. Decoding sweep on the same checkpoints.

Its four predictions, as written on 30 November, and how they came out:

| | Prediction | Outcome |
| --- | --- | --- |
| B1 | Filtered fine-tuning raises creativity and validation loss | LSTM +0.049 ± 0.017, transformer +0.018 ± 0.017; held for the LSTM only, so failed |
| B2 | Unfiltered fine-tuning does not raise creativity | held (−0.004 for both) |
| B3 | At equal validation loss it beats the temperature curve | held for the LSTM only, so failed |
| B4 | The gain is not a collapse onto few names | held |

Why this is a weak answer to the question above: the reporting rule stopped after 50 to 200
steps, and a fixed list invites the model to memorize the list.

## Second pass (written 1 December, before running): fresh samples every round

Same starting checkpoints. One run is 64 rounds. In each round:

1. Draw 5,000 names from the model as it is now (temperature 1, a new seed every round).
2. Keep the ones that pass the same filter as before **and that no earlier round of this run
   has trained on**. A name earns its place once.
3. Train 50 steps on what was kept (batches of 128, Adam, a quarter of the pretraining
   learning rate: 5e-4 for the LSTM, 2.5e-4 for the transformer).

That is 3,200 steps in all, the same as the first pass, so the two are comparable step for
step. Checkpoints after rounds 1, 2, 4, 8, 16, 32 and 64. The control arm runs the same loop
on unfiltered draws.

Selection uses the student only (no judge calls), and the judge that grades the result did
not pick any training name.

**What is reported.** The whole curve, creativity against round and against validation loss.
The headline number is the **last round**. No checkpoint is picked by looking at creativity.

**Guards against a hollow number.** For every checkpoint:

* creativity counting only names the run never trained on;
* exact copies of the real training names;
* distinct creative names in 10,000 samples, for the last round;
* the student-only rate next to the judge-based one. Selection is by the student, so if the
  model learns to please the student and not the judge, the gap between the two grows.

**Predictions.** A difference counts if it exceeds two standard errors of the three-seed
mean (judged sample plus the draw of 1,000 names), in both architectures.

| | Prediction |
| --- | --- |
| R1 | At round 64 the filtered arm is more creative than the starting checkpoint, and its validation loss is higher. |
| R2 | It is also more creative than the best decoding setting on the same checkpoint. |
| R3 | The unfiltered arm is not more creative than the starting checkpoint. |
| R4 | The gain survives the guards: creativity counting only names the run never trained on is above the starting checkpoint, and distinct creative names in 10,000 samples are at least as many. |
| R5 | The filtered arm with fresh samples ends higher than the first pass did at the same step (3,200). |

If R1 fails, the plain reading is that the loss minimum is close to the most this model
family can do on this score, and the report says so.

### Three versions of creativity (added 1 December, before running)

Which version of the score to carry forward is open, and the working rule is to go with the
one where post-training opens the largest gap over the lowest-loss model. So the loop above
runs once per version, each with its own filter, and every checkpoint of every run is scored
under all three:

| Version | A name counts when it is novel, the judge accepts it, and |
| --- | --- |
| base | nothing more |
| atypical | its 3-gram percentile is below 0.5: plausible without being the obvious string |
| no splice | it is not the front of one training name joined to the back of another |

These are the two originality versions from `scripts/sensitivity.py`, unchanged. The filter
of each arm is the same rule with the student in place of the judge. With the unfiltered
control that is four arms, 24 runs.

Reported for each version: the rate at the starting checkpoint, the rate at round 64 of the
arm trained for that version, and the difference. All three are shown whichever is largest.
R1 to R4 are checked for each version against its own arm. Cost rises to about 35,000 judge
calls at most, about $6.

## Cost

12 runs × 7 checkpoints at up to 200 judge calls, plus the 10,000-name check: under 20,000
calls, about $3.

## Not in this pass

Unlikelihood training and DPO (proposal stretch goals), other model sizes, and a selection
rule that asks for originality.
