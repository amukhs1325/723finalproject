# Decoding sweep and recovery

Regenerate with `python scripts/summarize_recovery.py`. Design and predictions: `docs/recovery_plan.md`,
written before these runs. Creativity is the judge-based rate.

Each number is the mean of 3 seeds; ± is its standard error (the judged sample plus the draw of 1,000 names).
The fine-tuned checkpoint
is the one with the lowest loss on its own held-out fine-tuning names, and the decoding setting is
the one the other two seeds score highest.

## Experiment A, recover: from the overfit end of the large runs

| architecture | arm | which | creativity | validation loss | copies of training names | copies of its own fine-tuning names | creativity without those | novel | distinct creative names in 10,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LSTM | starting checkpoint |  | 0.049 ± 0.004 | 3.765 | 0.924 |  |  | 0.059 | 513 |
| LSTM | early stopping (same run, lowest loss) | step 595, step 464 | 0.692 ± 0.012 | 2.365 | 0.042 |  |  | 0.858 | 6,933 |
| LSTM | best decoding setting | temperature 1.5 | 0.203 ± 0.008 | 3.059 | 0.667 |  |  | 0.280 | 1,968 |
| LSTM | fine-tuned, unfiltered | step 50 | 0.045 ± 0.004 | 3.766 | 0.927 | 0.576 | 0.044 ± 0.004 | 0.057 | 500 |
| LSTM | fine-tuned, filtered | step 100, step 200 | 0.082 ± 0.005 | 3.714 | 0.873 | 0.021 | 0.064 ± 0.004 | 0.103 | 843 |
| transformer | starting checkpoint |  | 0.080 ± 0.005 | 4.558 | 0.877 |  |  | 0.097 | 738 |
| transformer | early stopping (same run, lowest loss) | step 464, step 595 | 0.710 ± 0.012 | 2.397 | 0.036 |  |  | 0.874 | 6,962 |
| transformer | best decoding setting | temperature 1.5 | 0.218 ± 0.008 | 3.573 | 0.640 |  |  | 0.309 | 2,023 |
| transformer | fine-tuned, unfiltered | step 50 | 0.084 ± 0.005 | 4.579 | 0.870 | 0.521 | 0.077 ± 0.005 | 0.101 | 798 |
| transformer | fine-tuned, filtered | step 50, step 100 | 0.324 ± 0.009 | 4.033 | 0.544 | 0.063 | 0.269 ± 0.009 | 0.400 | 2,929 |

## Experiment B, improve: from the lowest-loss checkpoint of the medium runs

| architecture | arm | which | creativity | validation loss | copies of training names | copies of its own fine-tuning names | creativity without those | novel | distinct creative names in 10,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LSTM | starting checkpoint |  | 0.700 ± 0.012 | 2.363 | 0.044 |  |  | 0.856 | 6,962 |
| LSTM | best decoding setting | top-p 0.95 | 0.749 ± 0.011 | infinite (top-p) | 0.050 |  |  | 0.836 | 7,272 |
| LSTM | fine-tuned, unfiltered | step 50 | 0.696 ± 0.013 | 2.367 | 0.047 | 0.030 | 0.686 ± 0.013 | 0.855 | 7,098 |
| LSTM | fine-tuned, filtered | step 50 | 0.749 ± 0.012 | 2.368 | 0.036 | 0.015 | 0.734 ± 0.012 | 0.877 | 7,219 |
| transformer | starting checkpoint |  | 0.717 ± 0.012 | 2.394 | 0.035 |  |  | 0.875 | 6,980 |
| transformer | best decoding setting | top-p 0.9 | 0.777 ± 0.010 | infinite (top-p) | 0.049 |  |  | 0.844 | 7,492 |
| transformer | fine-tuned, unfiltered | step 50, step 100 | 0.713 ± 0.012 | 2.400 | 0.035 | 0.026 | 0.701 ± 0.012 | 0.880 | 6,852 |
| transformer | fine-tuned, filtered | step 50, step 100 | 0.736 ± 0.012 | 2.402 | 0.027 | 0.015 | 0.722 ± 0.012 | 0.896 | 7,404 |

## The predictions

A difference counts if it exceeds two standard errors, in both architectures.

|  | prediction | holds | LSTM | transformer |
| --- | --- | --- | --- | --- |
| A1 | filtered fine-tuning beats the overfit start, the unfiltered arm and the best decoding setting | no | vs. start +0.032 ± 0.006; vs. unfiltered +0.037 ± 0.006; vs. decoding -0.121 ± 0.009 | vs. start +0.244 ± 0.010; vs. unfiltered +0.240 ± 0.011; vs. decoding +0.105 ± 0.012 |
| A2 | it does not beat stopping early | yes | filtered minus early stopping -0.610 ± 0.013 | filtered minus early stopping -0.386 ± 0.016 |
| A3 | no decoding setting gets an overfit model within 0.10 of its lowest-loss checkpoint | yes | best setting 0.203, early stopping 0.692 | best setting 0.218, early stopping 0.710 |
| B1 | filtered fine-tuning from the loss minimum raises creativity and validation loss | no | creativity +0.049 ± 0.017, validation loss +0.005 | creativity +0.018 ± 0.017, validation loss +0.008 |
| B2 | unfiltered fine-tuning does not raise creativity | yes | unfiltered minus start -0.004 ± 0.018 | unfiltered minus start -0.004 ± 0.017 |
| B3 | at equal validation loss the filtered model beats the temperature curve | no | at loss 2.368: filtered minus temperature curve +0.047 ± 0.017 | at loss 2.402: filtered minus temperature curve +0.011 ± 0.017 |
| B4 | the gain is not a collapse onto few names | yes | distinct creative names in 10,000: 7,219 against 6,962 (± 153) | distinct creative names in 10,000: 7,404 against 6,980 (± 158) |

## The whole fine-tuning path

Not the planned comparison: the plan reports one checkpoint per run, chosen by held-out loss, and
that rule turned out to stop within 50 to 200 steps. These tables show what happens further on.
"Without its own names" is the creativity rate when exact copies of the run's own 9,000
fine-tuning names do not count. Mean of 3 seeds.

**A · LSTM**

| step | validation loss | filtered: creativity | filtered: without its own names | filtered: copies of its own names | filtered: copies of training names | unfiltered: creativity |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 3.765 | 0.049 | 0.049 | 0.000 | 0.924 | 0.049 |
| 50 | 3.743 | 0.058 | 0.047 | 0.012 | 0.913 | 0.045 |
| 100 | 3.726 | 0.075 | 0.062 | 0.017 | 0.888 | 0.050 |
| 200 | 3.695 | 0.107 | 0.079 | 0.034 | 0.842 | 0.056 |
| 400 | 3.658 | 0.181 | 0.115 | 0.074 | 0.741 | 0.052 |
| 800 | 3.620 | 0.298 | 0.176 | 0.136 | 0.604 | 0.062 |
| 1600 | 3.612 | 0.444 | 0.221 | 0.256 | 0.414 | 0.067 |
| 3200 | 3.695 | 0.588 | 0.228 | 0.424 | 0.243 | 0.074 |

Averaged over all 7 checkpoints: filtered minus unfiltered +0.192 ± 0.003; filtered minus the starting checkpoint +0.201 ± 0.005.

**A · transformer**

| step | validation loss | filtered: creativity | filtered: without its own names | filtered: copies of its own names | filtered: copies of training names | unfiltered: creativity |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 4.558 | 0.080 | 0.080 | 0.000 | 0.877 | 0.080 |
| 50 | 4.027 | 0.296 | 0.253 | 0.048 | 0.581 | 0.084 |
| 100 | 4.041 | 0.332 | 0.271 | 0.068 | 0.531 | 0.079 |
| 200 | 4.102 | 0.362 | 0.289 | 0.084 | 0.494 | 0.086 |
| 400 | 4.219 | 0.394 | 0.269 | 0.136 | 0.464 | 0.071 |
| 800 | 4.423 | 0.447 | 0.271 | 0.205 | 0.412 | 0.075 |
| 1600 | 4.753 | 0.518 | 0.225 | 0.348 | 0.320 | 0.076 |
| 3200 | 5.220 | 0.645 | 0.166 | 0.571 | 0.178 | 0.079 |

Averaged over all 7 checkpoints: filtered minus unfiltered +0.349 ± 0.004; filtered minus the starting checkpoint +0.348 ± 0.006.

**B · LSTM**

| step | validation loss | filtered: creativity | filtered: without its own names | filtered: copies of its own names | filtered: copies of training names | unfiltered: creativity |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 2.363 | 0.700 | 0.700 | 0.000 | 0.044 | 0.700 |
| 50 | 2.368 | 0.749 | 0.734 | 0.015 | 0.036 | 0.696 |
| 100 | 2.369 | 0.735 | 0.722 | 0.014 | 0.035 | 0.688 |
| 200 | 2.374 | 0.748 | 0.737 | 0.011 | 0.030 | 0.689 |
| 400 | 2.380 | 0.765 | 0.750 | 0.017 | 0.028 | 0.688 |
| 800 | 2.392 | 0.763 | 0.747 | 0.016 | 0.033 | 0.704 |
| 1600 | 2.421 | 0.753 | 0.737 | 0.020 | 0.029 | 0.708 |
| 3200 | 2.484 | 0.797 | 0.772 | 0.028 | 0.022 | 0.695 |

Averaged over all 7 checkpoints: filtered minus unfiltered +0.063 ± 0.007; filtered minus the starting checkpoint +0.059 ± 0.013.

**B · transformer**

| step | validation loss | filtered: creativity | filtered: without its own names | filtered: copies of its own names | filtered: copies of training names | unfiltered: creativity |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 2.394 | 0.717 | 0.717 | 0.000 | 0.035 | 0.717 |
| 50 | 2.402 | 0.723 | 0.713 | 0.014 | 0.027 | 0.703 |
| 100 | 2.406 | 0.762 | 0.750 | 0.016 | 0.028 | 0.701 |
| 200 | 2.410 | 0.735 | 0.720 | 0.016 | 0.024 | 0.704 |
| 400 | 2.416 | 0.757 | 0.741 | 0.019 | 0.029 | 0.704 |
| 800 | 2.426 | 0.766 | 0.748 | 0.019 | 0.025 | 0.694 |
| 1600 | 2.454 | 0.752 | 0.732 | 0.021 | 0.024 | 0.714 |
| 3200 | 2.550 | 0.759 | 0.728 | 0.034 | 0.020 | 0.722 |

Averaged over all 7 checkpoints: filtered minus unfiltered +0.045 ± 0.007; filtered minus the starting checkpoint +0.033 ± 0.013.

## Fine-tuning sets

Names drawn from the starting checkpoint, the share that passed the filter, and how many distinct
names the unfiltered arm's equally sized set holds. Mean of 3 seeds.

| experiment | arch | draws | pass_rate | set_size | unfiltered_distinct |
| --- | --- | --- | --- | --- | --- |
| A | lstm | 213328.000 | 0.048 | 10000.000 | 6578.333 |
| A | transformer | 146659.000 | 0.073 | 10000.000 | 6926.000 |
| B | lstm | 19995.667 | 0.786 | 10000.000 | 9807.333 |
| B | transformer | 19987.333 | 0.802 | 10000.000 | 9811.333 |
