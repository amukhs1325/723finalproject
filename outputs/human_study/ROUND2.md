# Second rating round

About 10 minutes. Same question and the same 1 to 5 scale as the first round, on 180 names
that come from our own models. Ten of them come back a second time.

Open **https://bloohunnits.github.io/723finalproject/round2/** on your phone or laptop. No
account, no install. (The same page is `round2/rating_app_round2.html` in this folder.)

1. Type your first name and press Start.
2. Tap 1 to 5 for each name (or press the number keys).
3. On the last screen press **Send my ratings** or **Copy my ratings**, and send the whole
   block of text to Andre.

Do it alone, in one sitting, and do not discuss the names until all three of us are done.
Do not open `round2/key.csv`: it says which model each name came from.

## Why a second round

Post-training raised the creativity score a lot (about 0.70 to about 0.80, and the two
originality versions roughly doubled). So far only the judge has graded those names. This
round checks whether people accept them at the rate the judge does. The names are a blind
mix from six sources: the lowest-loss model, the same model with its best decoding setting,
and four post-trained models.

## For Andre: after the ratings come in

```bash
python scripts/round2.py import <file with the pasted text>   # once per rater
python scripts/round2.py analyze                              # writes results/round2.md
```

Rater files stay out of git until everyone has rated.
