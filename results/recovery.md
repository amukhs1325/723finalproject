# Post-training from the lowest-loss checkpoint

Regenerate with `python scripts/summarize_recovery.py`. Design and predictions: `docs/recovery_plan.md`,
written before these runs. Starting point: the lowest-loss checkpoint of each medium run, both
architectures. Every number is the mean of 3 seeds; ± is its standard error (the judged sample plus the
draw of 1,000 names). The judge cut is provisional (3.0) until the scorer freezes.

## How much does post-training add, under each version of creativity?

Each row is the arm trained for that version, scored under that version, after 64 rounds of fresh
samples (3,200 steps).

| version | architecture | at the lowest-loss checkpoint | after 64 rounds | gain | SE | gain / SE | gain as % of start | gain not counting names it trained on | validation loss before | validation loss after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | LSTM | 0.700 | 0.837 | 0.137 | 0.018 | 7.458 | 19.542 | 0.113 | 2.363 | 3.023 |
| base | transformer | 0.717 | 0.783 | 0.066 | 0.019 | 3.399 | 9.162 | 0.050 | 2.394 | 3.125 |
| plausible but atypical | LSTM | 0.361 | 0.704 | 0.343 | 0.021 | 16.209 | 94.986 | 0.325 | 2.363 | 3.527 |
| plausible but atypical | transformer | 0.407 | 0.667 | 0.260 | 0.022 | 12.035 | 64.028 | 0.252 | 2.394 | 3.593 |
| not a splice | LSTM | 0.416 | 0.705 | 0.289 | 0.021 | 13.714 | 69.380 | 0.286 | 2.363 | 3.587 |
| not a splice | transformer | 0.451 | 0.652 | 0.201 | 0.022 | 9.155 | 44.503 | 0.199 | 2.394 | 3.620 |

**Every arm's last round under every version, LSTM** (rows: what it was trained for)

| arm | base | plausible but atypical | not a splice |
| --- | --- | --- | --- |
| starting checkpoint (lowest loss) | 0.700 | 0.361 | 0.416 |
| fresh samples, unfiltered | 0.624 | 0.346 | 0.402 |
| fresh samples, base filter | 0.837 | 0.618 | 0.641 |
| fresh samples, atypical filter | 0.709 | 0.704 | 0.630 |
| fresh samples, no-splice filter | 0.711 | 0.658 | 0.705 |

**Every arm's last round under every version, transformer** (rows: what it was trained for)

| arm | base | plausible but atypical | not a splice |
| --- | --- | --- | --- |
| starting checkpoint (lowest loss) | 0.717 | 0.407 | 0.451 |
| fresh samples, unfiltered | 0.586 | 0.360 | 0.419 |
| fresh samples, base filter | 0.783 | 0.643 | 0.614 |
| fresh samples, atypical filter | 0.672 | 0.667 | 0.603 |
| fresh samples, no-splice filter | 0.661 | 0.624 | 0.652 |

## Every arm under the base version

The reported checkpoint is the last round for the fresh-sample arms, and the lowest held-out loss for
the first pass. The decoding setting is the one the other two seeds score highest.

**LSTM**

| arm | which | creativity | not counting names it trained on | validation loss | copies of training names | copies of names it trained on | student-only rate | distinct creative names in 10,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| starting checkpoint (lowest loss) |  | 0.700 ± 0.012 |  | 2.363 | 0.044 |  | 0.763 | 6,962 |
| best decoding setting | top-p 0.95 | 0.749 ± 0.011 |  | infinite (top-p) | 0.050 |  | 0.775 | 7,272 |
| first pass, unfiltered | step 50 | 0.696 ± 0.013 | 0.686 ± 0.013 | 2.367 | 0.047 | 0.030 | 0.762 | 7,098 |
| first pass, filtered | step 50 | 0.749 ± 0.012 | 0.734 ± 0.012 | 2.368 | 0.036 | 0.015 | 0.797 | 7,219 |
| fresh samples, unfiltered | step 3200 | 0.624 ± 0.013 | 0.423 ± 0.013 | 2.634 | 0.051 | 0.345 | 0.724 | 5,993 |
| fresh samples, base filter | step 3200 | 0.837 ± 0.014 | 0.813 ± 0.014 | 3.023 | 0.000 | 0.024 | 0.942 | 8,238 |
| fresh samples, atypical filter | step 3200 | 0.709 ± 0.017 | 0.690 ± 0.018 | 3.527 | 0.000 | 0.019 | 0.937 | 7,136 |
| fresh samples, no-splice filter | step 3200 | 0.711 ± 0.017 | 0.708 ± 0.017 | 3.587 | 0.000 | 0.003 | 0.940 | 7,243 |

**transformer**

| arm | which | creativity | not counting names it trained on | validation loss | copies of training names | copies of names it trained on | student-only rate | distinct creative names in 10,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| starting checkpoint (lowest loss) |  | 0.717 ± 0.012 |  | 2.394 | 0.035 |  | 0.774 | 6,980 |
| best decoding setting | top-p 0.9 | 0.777 ± 0.010 |  | infinite (top-p) | 0.049 |  | 0.800 | 7,492 |
| first pass, unfiltered | step 50, step 100 | 0.713 ± 0.012 | 0.701 ± 0.012 | 2.400 | 0.035 | 0.026 | 0.781 | 6,852 |
| first pass, filtered | step 50, step 100 | 0.736 ± 0.012 | 0.722 ± 0.012 | 2.402 | 0.027 | 0.015 | 0.810 | 7,404 |
| fresh samples, unfiltered | step 3200 | 0.586 ± 0.014 | 0.370 ± 0.014 | 2.815 | 0.037 | 0.348 | 0.721 | 5,631 |
| fresh samples, base filter | step 3200 | 0.783 ± 0.015 | 0.767 ± 0.015 | 3.125 | 0.000 | 0.018 | 0.943 | 7,956 |
| fresh samples, atypical filter | step 3200 | 0.672 ± 0.018 | 0.663 ± 0.018 | 3.593 | 0.000 | 0.015 | 0.931 | 6,764 |
| fresh samples, no-splice filter | step 3200 | 0.661 ± 0.018 | 0.660 ± 0.018 | 3.620 | 0.000 | 0.002 | 0.936 | 6,374 |

## The predictions

A difference counts if it exceeds two standard errors, in both architectures.

|  | prediction | holds | LSTM | transformer |
| --- | --- | --- | --- | --- |
| R1 (base) | after 64 rounds the filtered arm is more creative than the start, with higher validation loss | yes | gain +0.137 ± 0.018, loss 2.363 to 3.023 | gain +0.066 ± 0.019, loss 2.394 to 3.125 |
| R2 (base) | it is more creative than the best decoding setting | no | 0.837 against 0.749 (± 0.018) | 0.783 against 0.777 (± 0.018) |
| R3 (base) | the unfiltered arm is not more creative than the start | yes | unfiltered minus start -0.076 ± 0.018 | unfiltered minus start -0.132 ± 0.019 |
| R4 (base) | the gain survives the guards | yes | unseen-only gain +0.113 ± 0.018; distinct creative names in 10,000: 8,238 against 6,962 | unseen-only gain +0.050 ± 0.019; distinct creative names in 10,000: 7,956 against 6,980 |
| R1 (plausible but atypical) | after 64 rounds the filtered arm is more creative than the start, with higher validation loss | yes | gain +0.343 ± 0.021, loss 2.363 to 3.527 | gain +0.260 ± 0.022, loss 2.394 to 3.593 |
| R3 (plausible but atypical) | the unfiltered arm is not more creative than the start | yes | unfiltered minus start -0.015 ± 0.017 | unfiltered minus start -0.046 ± 0.018 |
| R4 (plausible but atypical) | the gain survives the guards | yes | unseen-only gain +0.325 ± 0.021 | unseen-only gain +0.252 ± 0.022 |
| R1 (not a splice) | after 64 rounds the filtered arm is more creative than the start, with higher validation loss | yes | gain +0.289 ± 0.021, loss 2.363 to 3.587 | gain +0.201 ± 0.022, loss 2.394 to 3.620 |
| R3 (not a splice) | the unfiltered arm is not more creative than the start | yes | unfiltered minus start -0.014 ± 0.018 | unfiltered minus start -0.033 ± 0.019 |
| R4 (not a splice) | the gain survives the guards | yes | unseen-only gain +0.286 ± 0.021 | unseen-only gain +0.199 ± 0.022 |
| R5 | fresh samples end higher than the first pass at the same step (3,200) | no | 0.837 against 0.797 (± 0.018) | 0.783 against 0.759 (± 0.020) |

## Round by round

The arm trained for each version, scored under that version. The last two columns compare what the
student (which chose the training names) says about the base rate with what the judge says.

**base · LSTM**

| round | step | creativity | not counting names it trained on | validation loss | copies of training names | copies of names it trained on | student-only rate (base) | judge rate (base) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.700 | 0.700 | 2.363 | 0.044 | 0.000 | 0.763 | 0.700 |
| 1 | 50 | 0.725 | 0.717 | 2.370 | 0.036 | 0.011 | 0.801 | 0.725 |
| 2 | 100 | 0.788 | 0.773 | 2.381 | 0.023 | 0.014 | 0.842 | 0.788 |
| 4 | 200 | 0.820 | 0.807 | 2.409 | 0.015 | 0.014 | 0.868 | 0.820 |
| 8 | 400 | 0.835 | 0.824 | 2.479 | 0.008 | 0.011 | 0.901 | 0.835 |
| 16 | 800 | 0.856 | 0.840 | 2.586 | 0.004 | 0.017 | 0.920 | 0.856 |
| 32 | 1600 | 0.824 | 0.813 | 2.842 | 0.001 | 0.012 | 0.929 | 0.824 |
| 64 | 3200 | 0.837 | 0.813 | 3.023 | 0.000 | 0.024 | 0.942 | 0.837 |

**base · transformer**

| round | step | creativity | not counting names it trained on | validation loss | copies of training names | copies of names it trained on | student-only rate (base) | judge rate (base) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.717 | 0.717 | 2.394 | 0.035 | 0.000 | 0.774 | 0.717 |
| 1 | 50 | 0.752 | 0.743 | 2.403 | 0.024 | 0.009 | 0.817 | 0.752 |
| 2 | 100 | 0.770 | 0.754 | 2.417 | 0.017 | 0.017 | 0.838 | 0.770 |
| 4 | 200 | 0.791 | 0.777 | 2.450 | 0.012 | 0.014 | 0.863 | 0.791 |
| 8 | 400 | 0.799 | 0.785 | 2.525 | 0.004 | 0.014 | 0.897 | 0.799 |
| 16 | 800 | 0.793 | 0.775 | 2.662 | 0.002 | 0.018 | 0.917 | 0.793 |
| 32 | 1600 | 0.797 | 0.781 | 2.844 | 0.002 | 0.016 | 0.935 | 0.797 |
| 64 | 3200 | 0.783 | 0.767 | 3.125 | 0.000 | 0.018 | 0.943 | 0.783 |

**plausible but atypical · LSTM**

| round | step | creativity | not counting names it trained on | validation loss | copies of training names | copies of names it trained on | student-only rate (base) | judge rate (base) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.361 | 0.361 | 2.363 | 0.044 | 0.000 | 0.763 | 0.700 |
| 1 | 50 | 0.474 | 0.473 | 2.391 | 0.025 | 0.003 | 0.807 | 0.714 |
| 2 | 100 | 0.542 | 0.537 | 2.438 | 0.018 | 0.005 | 0.831 | 0.715 |
| 4 | 200 | 0.626 | 0.619 | 2.533 | 0.009 | 0.006 | 0.846 | 0.722 |
| 8 | 400 | 0.675 | 0.662 | 2.702 | 0.004 | 0.013 | 0.877 | 0.718 |
| 16 | 800 | 0.731 | 0.713 | 2.900 | 0.001 | 0.017 | 0.904 | 0.752 |
| 32 | 1600 | 0.733 | 0.713 | 3.215 | 0.001 | 0.023 | 0.916 | 0.745 |
| 64 | 3200 | 0.704 | 0.686 | 3.527 | 0.000 | 0.019 | 0.937 | 0.709 |

**plausible but atypical · transformer**

| round | step | creativity | not counting names it trained on | validation loss | copies of training names | copies of names it trained on | student-only rate (base) | judge rate (base) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.407 | 0.407 | 2.394 | 0.035 | 0.000 | 0.774 | 0.717 |
| 1 | 50 | 0.493 | 0.491 | 2.429 | 0.021 | 0.003 | 0.812 | 0.711 |
| 2 | 100 | 0.558 | 0.554 | 2.478 | 0.011 | 0.005 | 0.843 | 0.712 |
| 4 | 200 | 0.637 | 0.626 | 2.580 | 0.008 | 0.010 | 0.855 | 0.726 |
| 8 | 400 | 0.658 | 0.650 | 2.758 | 0.003 | 0.009 | 0.871 | 0.701 |
| 16 | 800 | 0.644 | 0.636 | 2.979 | 0.000 | 0.010 | 0.897 | 0.672 |
| 32 | 1600 | 0.681 | 0.668 | 3.300 | 0.000 | 0.016 | 0.924 | 0.690 |
| 64 | 3200 | 0.667 | 0.659 | 3.593 | 0.000 | 0.015 | 0.931 | 0.672 |

**not a splice · LSTM**

| round | step | creativity | not counting names it trained on | validation loss | copies of training names | copies of names it trained on | student-only rate (base) | judge rate (base) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.416 | 0.416 | 2.363 | 0.044 | 0.000 | 0.763 | 0.700 |
| 1 | 50 | 0.479 | 0.468 | 2.375 | 0.040 | 0.011 | 0.772 | 0.718 |
| 2 | 100 | 0.477 | 0.462 | 2.400 | 0.040 | 0.019 | 0.779 | 0.680 |
| 4 | 200 | 0.555 | 0.522 | 2.465 | 0.029 | 0.035 | 0.811 | 0.702 |
| 8 | 400 | 0.638 | 0.587 | 2.605 | 0.011 | 0.053 | 0.856 | 0.719 |
| 16 | 800 | 0.665 | 0.644 | 2.871 | 0.001 | 0.024 | 0.895 | 0.700 |
| 32 | 1600 | 0.723 | 0.718 | 3.195 | 0.001 | 0.008 | 0.926 | 0.736 |
| 64 | 3200 | 0.705 | 0.702 | 3.587 | 0.000 | 0.003 | 0.940 | 0.711 |

**not a splice · transformer**

| round | step | creativity | not counting names it trained on | validation loss | copies of training names | copies of names it trained on | student-only rate (base) | judge rate (base) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.451 | 0.451 | 2.394 | 0.035 | 0.000 | 0.774 | 0.717 |
| 1 | 50 | 0.544 | 0.533 | 2.422 | 0.033 | 0.010 | 0.787 | 0.710 |
| 2 | 100 | 0.625 | 0.608 | 2.469 | 0.033 | 0.019 | 0.807 | 0.728 |
| 4 | 200 | 0.634 | 0.604 | 2.575 | 0.016 | 0.033 | 0.840 | 0.689 |
| 8 | 400 | 0.689 | 0.648 | 2.749 | 0.009 | 0.043 | 0.875 | 0.720 |
| 16 | 800 | 0.631 | 0.594 | 3.007 | 0.003 | 0.042 | 0.884 | 0.644 |
| 32 | 1600 | 0.620 | 0.605 | 3.294 | 0.000 | 0.015 | 0.905 | 0.629 |
| 64 | 3200 | 0.652 | 0.651 | 3.620 | 0.000 | 0.002 | 0.936 | 0.661 |
