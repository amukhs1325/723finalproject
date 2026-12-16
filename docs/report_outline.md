# Report outline

Content for each section of the final report, as fragments. Generated with Claude from the
project's code and results on 2 December 2026; last updated 15 December with the second rating
round and the error analysis labels.

**How to use it** (the course rule, restated from `docs/work_split.md`): the owner of a section
writes it from these fragments in their own words. Nothing here is pasted into Overleaf, and
no draft goes back to an AI to be reworded. The scorer was frozen on 13 December from all three
raters (judge cut 3.0) and every table was regenerated; check each number against the file named
beside it before submitting.

Report rules from the template: at least 8 pages excluding references, NAACL two-column, at
least 10 papers cited, several tables and plots, due Friday 18 December.

---

## Figures and tables to place

| # | What | File | Goes in |
| --- | --- | --- | --- |
| Fig. 1 | loss, creativity and exact copies against training step, both architectures, three sizes | `results/figures/architectures.png` | Approach, pretraining result |
| Fig. 2 | creativity against validation loss, three versions: pretraining path, post-training, control | `results/figures/recovery_plane.png` | Approach, post-training result |
| Fig. 3 (optional) | same loss, two sides of the minimum | `results/figures/loss_vs_creativity_lstm.png` | Approach, "loss is not the score" |
| Tab. 1 | dataset and split sizes | README "Data" | Dataset |
| Tab. 2 | scorer on control sets (real held-out, copied, edited, shuffled, random, bigram) | `outputs/sanity_check.csv` | Baselines |
| Tab. 3 | per size and architecture: lowest loss, step, creativity there, held-out gap ± SE, copies start → end | `results/summary.md` | Approach |
| Tab. 4 | post-training gain under each version, with validation loss before and after | `results/recovery.md`, first table | Approach |
| Tab. 5 | every arm under the base version: start, decoding, first pass, fresh samples, control | `results/recovery.md`, "Every arm" | Approach |
| Tab. 6 | human agreement, judge against humans | `outputs/human_study/analysis.json` after the freeze | Dataset (annotation) |
| Tab. 7 | error analysis: scorer ruling against hand label | `results/error_analysis.md` | Error analysis |
| Tab. 8 | second rating round: per source, share people accept against share the judge accepts, creativity by each | `results/round2.md` | Approach (post-training) or Error analysis |

---

## 1. Problem statement

* question: is the language model with the lowest loss also the most creative one
* setting: character-level models, fantasy given names, small enough to train 18 runs on a laptop and sample thousands of names per checkpoint
* why names: a sample is one short string; "is it new" can be checked exactly against 12,386 training names; "is it a name" is something three people can rate in minutes
* creativity defined as novel and plausible: not a training name or a near variant of one, and accepted as a fantasy name
* loss and creativity measured separately: validation loss from held-out real names, creativity from the model's own samples
* three findings to announce
  * during pretraining, the lowest-loss checkpoint is as creative as any checkpoint, for LSTM and transformer, at three sizes; what destroys creativity is training past it
  * loss still is not the score: two checkpoints with the same validation loss differ by up to 0.2 in creativity; the LSTM reaches lower loss than the transformer and is not more creative
  * optimizing the score directly, starting from the lowest-loss model, raises creativity as the judge counts it from about 0.70 to 0.78 to 0.84 and roughly doubles two stricter versions, while validation loss goes from 2.4 to 3.0 or more
  * a blind human rating of those post-trained names does not confirm the gain: creativity by a person's ratings is 0.69 at the start, 0.56 after 64 rounds of the base filter, 0.27 and 0.07 for the two originality filters (one rater, 30 names per source)
* how the third and fourth fit together: the model learned what the automatic judge accepts, and the judge accepts things people do not (apostrophes and hyphens above all)
* caveat to state up front: the human check after post-training is one rater; the names get longer and use more apostrophes

## 2. Proposed vs. accomplished

Facts for the list (the list itself is ours to write):

| Proposed | Status | Fact behind it |
| --- | --- | --- |
| fantasy character names | done | 15,483 unique given names |
| town names as a second dataset | cut | never prepared; one dataset carried the whole grid |
| bigram baseline | done | with its decoding sweep |
| MLP with fixed context | cut | not built |
| LSTM at several sizes | done | 3 sizes × 3 seeds, 252 checkpoints |
| small transformer | done, extended | 3 sizes × 3 seeds matched to the LSTM parameter counts |
| creativity = novel + unique + plausible | done, changed | novelty became four checks instead of one edit-distance threshold; uniqueness folded in (a repeated sample counts once) |
| LLM judge calibrated on about 100 human ratings | done, extended | 120 names rated; soft ratings from token probabilities; a local student model and a corrected estimate so the judge sees 200 names per checkpoint, not all |
| decoding-only sweep | done | temperature and top-p on the lowest-loss checkpoints |
| rejection-sampling fine-tuning | done, changed | became 64 rounds of sample, filter, train, each round on fresh samples |
| unlikelihood training, DPO | cut | time |
| "recover lost creativity" framing | changed | nothing is lost at the loss minimum, so the question became how much post-training adds |

## 3. Related work (Vraj; at most 1.5 columns; 10 or more papers)

Themes the section has to cover, and what each one connects to in our work. Papers in
brackets are starting points to read and verify, not a vetted list.

* likelihood against sample quality in generative models: good likelihood and good samples can come apart [Theis et al. 2016]; ours is the small, fully measured case
* memorization and copying in language models: models reproduce training data [Carlini et al. 2021]; novelty of generated text measured against the training set [McCoy et al. 2023, RAVEN]; our copy rate going from 4% to 92% with overtraining
* creativity as novelty plus value [Boden]; computational creativity evaluation; our "novel and plausible"
* decoding and diversity: temperature, nucleus sampling [Holtzman et al. 2020]; our decoding baseline
* training objectives beyond likelihood: unlikelihood [Welleck et al. 2020], preference optimization [Rafailov et al. 2023], filtered or reward-weighted self-training; what we cut and what we ran
* models trained on their own outputs: collapse under unfiltered self-training [Shumailov et al. 2024]; our unfiltered arm falling while the filtered arm rises
* LLMs as judges and their agreement with people [Zheng et al. 2023]; distilling a judge [Hinton et al. 2015]; using a cheap predictor plus a small labeled sample without bias [Angelopoulos et al. 2023, prediction-powered inference]
* metric gaming: a model optimized against a learned scorer learns the scorer's blind spots; our student overstating the result by 0.10 to 0.16
* character-level name generation as a teaching task; the dataset's own char-RNN samples

## 4. Dataset

* source: Janelle Shane's crowdsourced D&D character names, May 2018, 20,887 entries, public GitHub repository
* unit: given name, the first word, with titles removed
* cleaning: accents to plain letters, lowercase, letters plus apostrophe and hyphen, length 2 to 15; 102 entries dropped; 15,483 unique names
* split by seed 723: train 12,386, validation 1,548, test 1,549; no name in two splits
* 28 characters plus an end marker, mean length 6.3
* what the test split is used for: counting exact hits on real unseen names only; no model or threshold was tuned on it
* thresholds of the scorer set from real validation names before any neural checkpoint was scored (spelling bar 1/6 cleared by 90% of real validation names; 3-gram order 3 by validation perplexity)

Annotation (required: who, how, agreement):

* round 1: 120 names rated 1 to 5 on "could this be the given name of a fantasy character", plus 60 pairs "same name or different"; a web page, each rater alone, own random order, 10 names shown twice, response times recorded; raters blind to where a name came from
* names drawn to span the range: real held-out names, edited names, shuffled, random strings, bigram and char-RNN samples
* half of the 120 sets the judge's cut, the other half tests the judge; the test half was opened once, at the freeze on 13 December
* raters: Andre, Agastya, Vraj; numbers in `outputs/human_study/analysis.json`
* agreement on the 120 names: Krippendorff's alpha (ordinal) 0.50; mean rater-to-rater Spearman 0.53
* self-consistency on the 10 repeated names, same rating both times / within one point: Agastya 60% / 80%, Andre 20% / 70%, Vraj 0% / 50%; median time per name 1.7 s, 1.5 s, 1.0 s
* judge cut chosen on the calibration half: expected rating >= 3.0 (kappa 0.66 there)
* test half, Spearman with the mean human rating: judge 0.77, distilled student 0.79, 3-gram 0.59
* test half, plausible yes/no against humans: accuracy 0.69, Cohen's kappa 0.40
* acceptance test (fixed beforehand: judge beats the 3-gram and is within 0.10 of rater-to-rater agreement): passed
* mean rating by source, human / judge: real held-out 3.54 / 4.43; char-RNN 3.59 / 4.43; 5-gram 3.02 / 3.96; 3-gram 2.58 / 3.39; bigram 2.27 / 3.32; shuffled 2.03 / 2.58; random strings 1.43 / 1.68 (judge rates higher than we do across the board, same ordering)
* pairs task, three raters, Krippendorff's alpha (nominal) 0.41; share of pairs called the same name: respelling 0.83, near copy 0.40, derived 0.08, under the spelling threshold 0.13, under the meaning threshold 0.13, distant 0.00
  * reading: the sound rule matches what we call the same name; the embedding (derived) rule does not
* round 2: 180 names, 30 each from the lowest-loss model, its best top-p setting, the base filter after 4 and 64 rounds, the atypical filter and the no-splice filter after 64 rounds; same question and scale, sources mixed and hidden; one rater (Andre); 10 names shown twice, same rating 70%, within one point 90%; median 1.4 s per name; `results/round2.md`; results in section 6
* error analysis labels: 150 names labeled by hand, section 7

## 5. Baselines

* character bigram with Witten-Bell smoothing: the floor; creativity 0.30 ± 0.02 at temperature 1 (3 seeds), best decoding setting 0.37 (top-p 0.8); `outputs/baseline/bigram_summary.csv`
* control sets through the scorer, `outputs/sanity_check.csv`: real held-out names 0.74; copied training names 0.00; one-letter edits 0.23; shuffled letters 0.31; random strings 0.05; a list of 20 names repeated 0.02; the dataset author's char-RNN samples 0.59; bigram 0.27
  * reading: the score rejects copies, noise and repetition, and real unseen names set the reference level
* 3-gram plausibility as the baseline for the judge: the judge is adopted only if it tracks the human ratings better than the 3-gram on the held-out half
* decoding as the baseline for post-training: temperature 0.5 to 1.5 and top-p 0.5 to 0.95 on the lowest-loss checkpoints; best is top-p 0.9 to 0.95, creativity 0.75 (LSTM) and 0.78 (transformer); at top-p 0.9 the model can no longer produce half of the real held-out names
* unfiltered self-training as the control for post-training: same loop, no filter
* hyperparameters: LSTM Adam 2e-3; transformer Adam 1e-3, picked from 4,000-step pilots on validation loss alone before any transformer sample was scored; batch 128; gradient clipping 1; no dropout or weight decay because the runs are meant to overfit; 40,000 steps; 28 log-spaced checkpoints
* nothing tuned on the test split

## 6. Approach

The score

* novelty, deterministic, first rule that applies: exact copy; same sound key as a training name; spelling similarity above 5/6; embedding cosine above the 95th percentile of real names; on a list of famous fantasy names
* length gate 3 to 15
* plausibility by an LLM judge (gpt-4.1-mini, dated snapshot, temperature 0), one name per call because rating 25 names per call changed 30% of ratings when batch-mates changed; rating is the expected value over the model's probabilities for 1 to 5
* ratings cached in the repository (about 152,000 names), so scoring needs no API key
* student: 55,000-parameter character model, ensemble of 5, trained on the judge's five probabilities; 0.84 correlation and 87% yes/no agreement with the judge on held-out checkpoints; overstates plausibility by 6 to 13 points depending on training step, so never reported alone
* corrected estimate: student on every novel name, judge on a random 200, difference added back; unbiased whatever the student's error; 95% interval covered the truth 94.9% of the time in a check; about half the judge calls for the same accuracy
* standard error of a creativity rate: the judged-sample error plus the error of drawing 1,000 names

Models and runs

* LSTM: one layer over 32-dimensional embeddings, hidden 60 / 138 / 296, parameters 25,321 / 99,967 / 400,325
* transformer: decoder-only, pre-norm, 2 layers width 30, 4 layers width 44, 4 layers width 90; parameters 24,989 / 99,029 / 401,249, within 1.4% of the LSTM
* 3 seeds each; every checkpoint: 1,000 samples at temperature 1, scored
* comparing "most creative checkpoint" with "lowest-loss checkpoint" without picking the best of 28 noisy numbers: the creative step for a run is chosen by the other two seeds

Pretraining result (Fig. 1, Tab. 3)

* lowest validation loss: LSTM 2.366 / 2.363 / 2.365, transformer 2.397 / 2.394 / 2.397; bigger models get there sooner (steps 1,601 / 976 / 464 for the LSTM)
* creativity at that checkpoint: LSTM 0.719 / 0.700 / 0.692, transformer 0.710 / 0.717 / 0.710
* held-out gap to the most creative step: between −0.025 and +0.010, each ± 0.018; no size or architecture shows a gap
* past the minimum: exact copies from 4% to 66% (medium) and 92% (large LSTM), creativity to 0.05 to 0.08 for the large models; small models barely overfit (8% to 11% copies)
* loss is not the score: at 0.2 nats above the minimum, the overfit side scores 0.68 and the undertrained side 0.48 (small LSTM); LSTM loss lower than transformer loss by 0.03 at every size, creativity level
* robustness: stricter judge cuts and the 3-gram in place of the judge give the same picture; two stricter versions of the score (not a splice, plausible but atypical) peak a little before the loss minimum for the LSTM and the small transformer but not for the medium and large transformer; reported as not robust

Post-training (Fig. 2, Tab. 4, Tab. 5)

* design and predictions committed to the repository before the runs (`docs/recovery_plan.md`)
* start: lowest-loss checkpoint of each medium run, both architectures, 3 seeds
* 64 rounds; each round draws 5,000 names from the current model, keeps those passing the filter and never trained on before, trains 50 steps at a quarter of the pretraining learning rate
* filter uses the student, so the judge that grades the result chose no training name
* one arm per version of the score, plus the unfiltered control; every checkpoint scored under all three versions
* base version: 0.700 → 0.837 (LSTM), 0.717 → 0.783 (transformer); validation loss 2.36 → 3.02 and 2.39 → 3.13
* plausible but atypical: 0.361 → 0.704 and 0.407 → 0.667
* not a splice: 0.416 → 0.705 and 0.451 → 0.652
* standard errors of the gains 0.018 to 0.022
* most of the base gain within 4 to 8 rounds, at validation loss 2.4 to 2.5; later rounds add loss, not creativity
* control: unfiltered arm falls to 0.62 and 0.59; a third of its samples repeat names it trained on
* not reciting: training-name copies to zero; 2% of samples repeat a name the run trained on; gain almost unchanged when those are excluded; about 8,000 distinct creative names in 10,000 samples against about 7,000
* against decoding: clearly above top-p for the LSTM (0.837 against 0.749), level for the transformer (0.783 against 0.777)
* predictions: gain with higher loss, control does not gain, gain survives the guards: held for all three versions; beats decoding, beats the first single-round attempt: LSTM only
* second rating round (Tab. 8, `results/round2.md`), share of names accepted, person / judge: lowest-loss 0.80 / 0.77; best top-p 0.80 / 0.97; base 4 rounds 0.63 / 0.83; base 64 rounds 0.57 / 0.83; atypical 64 rounds 0.27 / 0.77; no-splice 64 rounds 0.07 / 0.67
  * standard error of the person's share 0.05 to 0.09 per source (30 names each)
  * creativity (novel share times accepted share), person / judge on the same names: 0.69 / 0.66; 0.67 / 0.81; 0.59 / 0.77; 0.56 / 0.82; 0.27 / 0.76; 0.07 / 0.67
  * the judge and the person agree at the start (difference 0.03) and drift apart with post-training (0.20, 0.27, 0.50, 0.60)
  * base filter: 0.69 to 0.56 is inside the noise of 30 names per source, so "no gain seen by a person", not "a loss"; the two originality filters are clearly lower
  * names with an apostrophe or hyphen (31 of 180): person accepts 0.00, mean rating 1.00; judge accepts 0.94; without one: 0.63 against 0.78
  * across all 180 names: Spearman between the person and the judge 0.48, same yes/no on 62% (0.77 Spearman on the round-1 test half, which had no post-trained names)
  * limits of this check: one rater, who knew the hypothesis but not the source of any name; 30 names per source
* first attempt, kept in the report as a negative result: one round on a fixed set of 9,000 own samples, stopped at the lowest held-out loss, moved creativity by 0.02 to 0.05

Files, libraries, compute

* who wrote which files: table in `docs/work_split.md`, "Who owns what"; `git log` for the record
* libraries: PyTorch, NumPy, pandas, matplotlib, sentence-transformers (all-MiniLM-L6-v2, pinned revision), RapidFuzz, pytest
* compute: one laptop, CPU; LSTM runs 6 min / 13 min / about 3 h, transformer 20 min / 1 h / about 5 h with nine runs at once; a post-training run about 17 minutes
* judge: about 152,000 calls in total, estimated $25 (estimate from prompt size, not checked against the bill)
* 50 unit tests

## 7. Error analysis (required: 100 to 200 examples by hand)

* 150 names from the lowest-loss medium checkpoints, sampled across the scorer's rulings (copy 10, respelling 25, near copy 25, derived 25, novel but implausible 35, creative 30), labeled as good / variant / fragment / gibberish / real-world name / other without seeing the scorer's ruling, with the closest training name shown; one labeler (Andre); `results/error_analysis.md` (Tab. 7)
* totals: good 101, gibberish 30, variant 18, real-world 1
* labeler agrees with the ruling: copy 10 of 10; creative 24 of 30; implausible 22 of 35; respelling 5 of 25; near copy 1 of 25; derived 1 of 25
* main disagreement: 64 of the 75 names ruled respelling, near copy or derived were labeled good; examples `danisa` (near danica), `odrian` (near adrian), `havon` (near davon), `kelys` (near kelos), `jyra` (near kyra)
  * reading: the scorer's bar for "new" is stricter than a person's; its creativity rate is a lower bound on what a person would call new and good
  * same direction as the pairs task for the embedding rule (derived: 0.08 called the same name); for respelling the pairs task had 0.83 called the same name, the labels only 5 of 25, so the two tasks disagree there and that goes in as stated
* ruled implausible, labeled good, 13 of 35: `king`, `allien`, `havne`, `giph`, `vompayre`
* scored creative, labeled otherwise, 6 of 30: `ahangir`, `yliedrum`, `'arkuus`, `tr'gadin`, `urtryah` (gibberish), `edryn` (variant of edren)
* known weak points to check against the labels: the embedding rule (both raters reject it in the pairs task); short names (every real 3-letter name is one edit from a training name); real-world names that are not in the training set
* what post-training does to the names: mean length 6.3 → about 8 (base), 7.2 (atypical), 9.3 to 10.1 (no splice); the originality arms lean on apostrophes and hyphens (`kah'gi'aa`, `toa'utu`, `zomu'-udea`)
* the student against the judge: 0.94 by the student's count, 0.84 and 0.78 by the judge's; the gap grew from 0.06 to 0.10 and 0.16 over 64 rounds
* round 2 as error analysis of the judge: it accepts 94% of names with an apostrophe or hyphen, the rater 0%; that single blind spot accounts for most of the gap on the two originality filters

## 8. Contributions of group members

Facts to draw on (each of us writes our own):

* Agastya: repository, data pipeline, first creativity scorer, shared sampling code, bigram baseline and its decoding sweep (first commit, 15 November); merged the scorer; rated round 1
* Andre: scorer v2, judge, student and corrected estimate, rating pages and their analysis, LSTM and transformer models and grids, run summaries and figures, sensitivity analyses, decoding sweep, post-training experiments, error-analysis sheet
* Vraj: proposal and the Overleaf project; related work; *(add what is done by the 18th)*
* all: ratings, own report sections

## 9. Conclusion

* for these models and this score, stopping at the lowest validation loss gives as creative a model as any point of pretraining
* optimizing the score directly finds models the automatic score rates higher, at clearly higher loss
* a blind human rating does not see that gain; for the originality filters it sees much worse names
* so two things came apart in this project, not one: loss from the creativity score, and the creativity score from human judgment once a model is trained against it
* the more the score asks for originality, the larger the gain by the judge, the larger the loss paid, and the larger the gap to the human rating
* limits: one dataset, small models, one judge model; moderate rater agreement (alpha 0.50) and one rater with low self-consistency; round 2 and the error labels each come from one person; 30 names per source in round 2; a model trained against a learned filter learns the filter
* what we would do next: human ratings in the loop; a filter the model cannot satisfy with punctuation; larger models; a second domain

## 10. AI Disclosure

* Claude (Claude Code) used for: code, running experiments, figures, analysis, repository documentation and pull-request text, and outlines like this one
* an OpenAI model (gpt-4.1-mini) is part of the method: it is the plausibility judge
* not used for: any sentence of the report; drafts were not sent to an AI for rewording
* *(each of us adds how we used AI individually)*

---

## Numbers after the freeze

Frozen 13 December 2026, three raters, cut 3.0 (the same value as the provisional cut).
`results/summary.md`, `results/sensitivity*.md` and `results/recovery.md` were regenerated and
did not change. The control sets and the bigram baseline did change, because they were scored
with the 3-gram before and with the judge now (section 5 has the new values). Added 15 December:
`results/round2.md` (second rating round, one rater) and `results/error_analysis.md` (150 labels,
one labeler). Nothing in the scorer or the other tables changed.
