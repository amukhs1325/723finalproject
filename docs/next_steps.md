# What is left, and who does it

Written 2 December 2026, updated 13 December. The report is due **Friday 18 December**.

**The code is finished.** Both model grids, the decoding sweep and the post-training
experiment are trained, scored and written up (`README.md`, `results/`). What remains is
rating, labeling, merging and writing. Nothing below needs anyone to train a model.

## Where the project landed, in four lines

* During pretraining, the lowest-loss checkpoint is as creative as any checkpoint, for the LSTM and the transformer at three sizes. Training past it is what kills creativity.
* Loss still is not the score: at the same validation loss an overfit checkpoint and an undertrained one differ by up to 0.2.
* Starting from the lowest-loss model and optimizing the score directly raises creativity from about 0.70 to 0.78 to 0.84, and roughly doubles two stricter versions, while validation loss goes from 2.4 to 3.0 or more.
* Caveat: after post-training only the automatic judge has graded the names, and the names got longer and gained apostrophes. That is what the second rating round is for.

Figures: `results/figures/architectures.png` and `results/figures/recovery_plane.png`.
Numbers: `results/summary.md` and `results/recovery.md`.

## Update, 13 December

The scorer is **frozen**: all three of us did the first rating page, the judge's cut came out
at 3.0 (the provisional value) and the judge passed its acceptance test on the held-out half.
Every table and figure was regenerated. The pretraining and post-training numbers did not
move; the control sets and the bigram baseline did (they are scored with the judge now).
Agreement numbers for the report are in `outputs/human_study/analysis.json` and in section 4 of
`docs/report_outline.md`.

What is left, by person. The short items at the top of each table block the last numbers in
the report.

## Vraj

| | What | Time | By |
| --- | --- | --- | --- |
| 1 | **Second rating page**: https://bloohunnits.github.io/723finalproject/round2/ . Same question, names from our own post-trained models. Send Andre the text block. Without it the post-training result has no human check. | 10 min | Mon 14 Dec |
| 2 | **Related work**: at least 10 papers, at most 1.5 columns. `docs/report_outline.md`, section 3, lists the themes and a starting paper for each. Read and check each one before citing it. | | Tue 15 Dec |
| 3 | **Your report sections** (below). | | Wed 16 Dec |

## Agastya

| | What | Time | By |
| --- | --- | --- | --- |
| 1 | **Merge pull request #2, then #3**, in that order (#3 sits on top of #2). Nothing else has changed `main` since #1. The repository link goes to the course staff, so `main` has to have everything. | 5 min | Mon 14 Dec |
| 2 | **Second rating page**: https://bloohunnits.github.io/723finalproject/round2/ . Send Andre the text block. | 10 min | Mon 14 Dec |
| 3 | **Your report sections** (below). | | Wed 16 Dec |

## Andre

| | What | Time | By |
| --- | --- | --- | --- |
| 1 | Second rating page, same as everyone. | 10 min | Mon 14 Dec |
| 2 | **Error analysis labels**: https://bloohunnits.github.io/723finalproject/errors/ . 150 generated names, one at a time, six buttons. Any one of us can do it; send Andre the text block. Then `python scripts/error_sheet.py import <file>` and `python scripts/error_sheet.py analyze`. The report requires 100 to 200 hand-checked examples. | 15 min | Mon 14 Dec |
| 3 | When second-round text arrives: `python scripts/round2.py import <file>`, and once all are in, `python scripts/regenerate.py --from round2`. | | as they come |
| 4 | Your report sections (below). | | Wed 16 Dec |

## The report

Rules (course policy, enforced with Pangram): every sentence in Overleaf is typed by one of
us. `docs/report_outline.md` has the content for each section as fragments, with every
number and figure placed. Write from it; do not paste it, and do not send drafts to an AI to
be reworded.

Proposed split, change it in the group chat:

| Section | Who |
| --- | --- |
| 1 Problem statement, 9 Conclusion | Vraj |
| 3 Related work | Vraj |
| 2 Proposed vs. accomplished, 4 Dataset and annotation, 5 Baselines | Agastya |
| 6 Approach and results, 7 Error analysis | Andre |
| 8 Contributions, 10 AI Disclosure | each of us writes our own part |

Dates:

| By | What |
| --- | --- |
| Mon 14 Dec | pull requests merged; second-round ratings in; error analysis labeled |
| Tue 15 Dec | related-work paper list |
| Wed 16 Dec | every section drafted in Overleaf |
| Thu 17 Dec | full 8-page draft; Pangram check on the PDF and on pasted text |
| Fri 18 Dec | PDF to Gradescope; public repository link emailed to the course staff |

## If you want to check or rerun anything

```bash
pip install -r requirements.txt
python -m pytest tests                  # 50 tests, no API key needed
python scripts/regenerate.py --list     # every table and figure, and the script that makes it
```

Tables rebuild from the samples and judge ratings stored in the repository; no weights and
no API key are needed for that. Training commands are in the README.
