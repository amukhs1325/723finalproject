# What is left, and who does it

Written 2 December 2026. The report is due **Friday 18 December**.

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

## Vraj

| | What | Time | By |
| --- | --- | --- | --- |
| 1 | **First rating page**: https://bloohunnits.github.io/723finalproject/ . Send Andre the text block it shows at the end. This is the one thing blocking the final numbers: the judge's cut is set from all three of our ratings. | 15 min | Fri 4 Dec |
| 2 | **Second rating page**: https://bloohunnits.github.io/723finalproject/round2/ . Same question, names from our own models. Send Andre the text block. | 10 min | Sun 6 Dec |
| 3 | **Related work**: at least 10 papers, at most 1.5 columns. `docs/report_outline.md`, section 3, lists the themes and a starting paper for each. Read and check each one before citing it. | | Thu 10 Dec |
| 4 | **Your report sections** (proposed below). | | Mon 14 Dec |

## Agastya

| | What | Time | By |
| --- | --- | --- | --- |
| 1 | **Merge pull request #2, then #3**, in that order (#3 sits on top of #2). Nothing else has changed `main` since #1. | 5 min | Fri 4 Dec |
| 2 | **Second rating page**: https://bloohunnits.github.io/723finalproject/round2/ . Send Andre the text block. | 10 min | Sun 6 Dec |
| 3 | **Your report sections** (proposed below). | | Mon 14 Dec |

## Andre

| | What | Time | By |
| --- | --- | --- | --- |
| 1 | Second rating page, same as everyone. | 10 min | Sun 6 Dec |
| 2 | Label the 150 names in `outputs/error_analysis/sheet.csv` (labels are listed at the top of `scripts/error_sheet.py`), then `python scripts/error_sheet.py analyze`. The report requires 100 to 200 hand-checked examples. | 20 min | Sun 6 Dec |
| 3 | When a rater's text arrives: `python scripts/human_tasks.py import <file>` (first round) or `python scripts/round2.py import <file>` (second round). | | as they come |
| 4 | Freeze, once the first-round ratings are in: `python scripts/human_tasks.py analyze --fill-judge --freeze`, then `python scripts/regenerate.py --fill-judge`. That rebuilds every table and figure at the final cut. Then update the numbers marked provisional in the README and the outline. | 1.5 h, mostly waiting | Mon 7 Dec |
| 5 | Your report sections (proposed below). | | Mon 14 Dec |

## One decision for the three of us

If a third set of first-round ratings is not in by **Sunday 6 December**, do we freeze the
scorer on two raters and say so in the report? Waiting longer leaves no time to regenerate
the numbers before we write.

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
| Fri 4 Dec | pull requests merged; Vraj's first-round ratings in |
| Sun 6 Dec | second-round ratings in; error analysis labeled |
| Mon 7 Dec | scorer frozen, all numbers final |
| Wed 9 Dec | Exam 2 |
| Thu 10 Dec | related-work paper list |
| Mon 14 Dec | every section drafted in Overleaf |
| Wed 16 Dec | full 8-page draft; Pangram check on the PDF and on pasted text |
| Fri 18 Dec | PDF to Gradescope; public repository link emailed to the course staff |

## If you want to check or rerun anything

```bash
pip install -r requirements.txt
python -m pytest tests                  # 50 tests, no API key needed
python scripts/regenerate.py --list     # every table and figure, and the script that makes it
```

Tables rebuild from the samples and judge ratings stored in the repository; no weights and
no API key are needed for that. Training commands are in the README.
