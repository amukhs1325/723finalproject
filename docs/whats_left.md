# What is left before Friday 18 December (everything except writing the report)

Written 13 December 2026. The code is finished and the numbers are final. Four things are
left that are not writing, and they add up to about an hour across the three of us.

## 1. Merge pull requests #2 and #3 (Agastya, 5 minutes)

* #2: https://github.com/amukhs1325/723finalproject/pull/2 (transformer grid)
* #3: https://github.com/amukhs1325/723finalproject/pull/3 (decoding sweep, post-training, frozen scorer, final tables)
* Merge #2 first, then #3. Both are clean against `main`.

**Why it matters.** We email the course staff a link to this repository. Right now `main` has
the data pipeline, the scorer and the LSTM grid only. Every transformer run, the decoding
sweep, the post-training experiment, the frozen scorer and all the final tables and figures
are in these two pull requests. Until they are merged, the public repository does not contain
most of what the report describes.

Only Agastya can do this (Andre and Vraj do not have write access). Adding `bloohunnits` as a
collaborator in the repository settings would also work.

## 2. Error analysis labels (any one of us, 15 minutes)

* Page: https://bloohunnits.github.io/723finalproject/errors/
* 150 names our models generated, one per screen, next to the closest training name. Pick one
  of six labels (good, variant, fragment, gibberish, real, other). Works on a phone.
* At the end it shows a block of text. Send it to Andre.

**Why it matters.** The report template has a required error-analysis section built on 100 to
200 examples examined by hand. This is that. It compares what a person says about each name
with what our scorer said, so it shows where the scorer is wrong. Section 7 has no table until
someone does it, and it has to be a person: a label from a model would not be a manual check.

## 3. Second rating page (optional, 10 minutes each)

* Page: https://bloohunnits.github.io/723finalproject/round2/
* Same question as the first rating page, on names from our post-trained models.

**Why it matters.** Our main post-training result (creativity from about 0.70 to 0.78 to 0.84)
is graded only by the automatic judge. Those names are longer and use more apostrophes and
hyphens than the names the judge was checked on, so the judge may be too generous with them.
This page is the only human check on that result. If nobody does it, the report says the
post-trained names were graded by the judge alone. If even one or two of us do it, we can say
whether people agree.

The first rating page is done by all three of us. Nothing else is needed there.

## 4. Submission (Friday 18 December)

* Pangram check on the PDF and on the pasted text before submitting.
* PDF to Gradescope.
* Email the public repository link to the course staff (after step 1).

**Why it matters.** The course gives a zero for text flagged as AI-written, and it checks.
The repository link is part of the submission.

## Already done, nothing to do

* Data, scorer, LSTM and transformer grids, decoding sweep, post-training: trained and scored.
* First rating round: all three of us. Scorer frozen on 13 December, judge cut 3.0, acceptance
  test passed.
* Every table and figure regenerated at the frozen cut (`python scripts/regenerate.py --list`).

The report itself is tracked in `docs/next_steps.md` and `docs/report_outline.md` (both arrive
with pull request #3).
