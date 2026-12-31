# Experiment 21 — Final Model Selection

## Primary candidate

Top-200 Mutual Information + Extra Trees.

## Compact alternative

Consensus-80 sensor configuration.

## Repeated nested-CV and threshold-aware results

|   experiment | configuration   | metric      |     mean |       std |   evaluations |
|-------------:|:----------------|:------------|---------:|----------:|--------------:|
|           10 | top200          | pr_auc      | 0.207216 | 0.0575904 |            15 |
|           10 | top200          | roc_auc     | 0.754874 | 0.041347  |            15 |
|           12 | top200          | pr_auc      | 0.203078 | 0.044999  |            15 |
|           12 | top200          | roc_auc     | 0.739409 | 0.0553164 |            15 |
|           12 | top200          | precision   | 0.170865 | 0.0501701 |            15 |
|           12 | top200          | recall      | 0.385238 | 0.235711  |            15 |
|           12 | top200          | f1          | 0.208144 | 0.0696802 |            15 |
|           12 | top200          | specificity | 0.852589 | 0.112413  |            15 |
|           12 | top200          | fpr         | 0.147411 | 0.112413  |            15 |
|           12 | top200          | threshold   | 0.15     | 0.0437526 |            15 |
|           10 | consensus80     | pr_auc      | 0.207521 | 0.0510969 |            15 |
|           10 | consensus80     | roc_auc     | 0.752477 | 0.0423411 |            15 |
|           12 | consensus80     | pr_auc      | 0.184787 | 0.0425398 |            15 |
|           12 | consensus80     | roc_auc     | 0.729933 | 0.0508876 |            15 |
|           12 | consensus80     | precision   | 0.155596 | 0.0337592 |            15 |
|           12 | consensus80     | recall      | 0.313968 | 0.159797  |            15 |
|           12 | consensus80     | f1          | 0.194497 | 0.0477264 |            15 |
|           12 | consensus80     | specificity | 0.873764 | 0.0712191 |            15 |
|           12 | consensus80     | fpr         | 0.126236 | 0.0712191 |            15 |
|           12 | consensus80     | threshold   | 0.162667 | 0.0298727 |            15 |

## Methodological limitations

- Repeated cross-validation test folds overlap across repeats.
- Experiment 10 inner-fold preprocessing is not independently refitted inside every inner fold.
- Experiment 12 fits the model on the fit subset and uses validation data for threshold selection.
- No independent external test dataset has been evaluated.
- Experiment 18 uses a sensor list identified in earlier experiments and is exploratory.

## Decision

Top-200 is the provisional primary predictive candidate. Consensus-80 is retained as a compact alternative. Neither is claimed to be independently validated or production-ready.


## Methodology correction

Experiment 10 independently fits imputation and variance filtering inside each inner training fold. Its earlier description as having an inner preprocessing limitation was incorrect. Experiment 12 retains the inner stability preprocessing limitation described in the JSON record.
