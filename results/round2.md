# Second rating round: names from the post-trained models

Regenerate with `python scripts/round2.py analyze`. Same question and scale as the first round.
1 rater(s): andre. 180 names, 30 per source, shown blind and mixed.

andre gave a repeated name the same rating 70% of the time, within one point 90%.

## By source

Accept means a mean rating of 3 or more for people, and the judge's cut for the judge. Creativity is
the share of samples that are novel times the share of those that are accepted.

| source | names | mean human rating | mean judge rating | people accept | judge accepts | judge minus people | SE of people's share | novel names per sample | creativity by people | creativity by the judge, same names |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lowest-loss checkpoint | 30 | 3.633 | 4.065 | 0.800 | 0.767 | -0.033 | 0.073 | 0.864 | 0.691 | 0.662 |
| best top-p setting | 30 | 3.667 | 4.482 | 0.800 | 0.967 | 0.167 | 0.073 | 0.837 | 0.670 | 0.810 |
| base filter, 4 rounds | 30 | 3.100 | 4.180 | 0.633 | 0.833 | 0.200 | 0.088 | 0.927 | 0.587 | 0.772 |
| base filter, 64 rounds | 30 | 3.200 | 4.093 | 0.567 | 0.833 | 0.267 | 0.090 | 0.988 | 0.560 | 0.823 |
| atypical filter, 64 rounds | 30 | 1.833 | 3.483 | 0.267 | 0.767 | 0.500 | 0.081 | 0.994 | 0.265 | 0.762 |
| no-splice filter, 64 rounds | 30 | 1.400 | 3.467 | 0.067 | 0.667 | 0.600 | 0.046 | 0.999 | 0.067 | 0.666 |

Across all 180 names: Spearman between the mean human rating and the judge 0.476; same yes/no on 62% of names.

## Names with an apostrophe or a hyphen

| has one | mean human rating | mean judge rating | people accept | judge accepts | names |
| --- | --- | --- | --- | --- | --- |
| False | 3.181 | 3.989 | 0.631 | 0.779 | 149 |
| True | 1.000 | 3.833 | 0.000 | 0.935 | 31 |
