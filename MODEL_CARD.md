# Model Card: AI-Driven Semiconductor Defect Prediction

## 1. Model Overview

This model card documents two machine-learning candidates developed for binary PASS/FAIL classification using sensor measurements from the UCI SECOM semiconductor manufacturing dataset.

The models are research prototypes intended to support reproducible experimentation in semiconductor process analytics. They are not certified for production use or autonomous manufacturing decisions.

| Field | Description |
|---|---|
| Project | AI-Driven Semiconductor Defect Prediction |
| Dataset | UCI SECOM |
| Task | Binary classification |
| Target classes | PASS (0), FAIL (1) |
| Model family | ExtraTrees classifiers |
| Primary candidate | Top200 |
| Compact alternative | Consensus80 |
| Research status | Prototype; independent external validation outstanding |

## 2. Intended Use

### Appropriate uses

- Academic and applied machine-learning research.
- Exploring sensor-based semiconductor manufacturing defect prediction.
- Comparing feature-selection strategies.
- Studying class imbalance and decision-threshold trade-offs.
- Demonstrating reproducible model training and inference workflows.

### Uses that are not supported

- Autonomous wafer acceptance or rejection.
- Production process control without independent qualification.
- Safety-critical decisions.
- Treating predicted probabilities as calibrated probabilities of physical defect without calibration assessment.
- Treating selected sensors or feature importance as causal explanations.

A prediction should be treated as a model-generated signal for further investigation, not as a manufacturing disposition.

## 3. Dataset

**Source:** UCI Machine Learning Repository — SECOM dataset.

| Dataset characteristic | Value |
|---|---:|
| Samples | 1,567 |
| Original sensor features | 590 |
| PASS samples | 1,463 |
| FAIL samples | 104 |
| Missing sensor values | 41,951 |
| FAIL prevalence | Approximately 6.64% |

The dataset is strongly imbalanced. Consequently, accuracy alone is not a sufficient measure of performance. Precision, recall, F1-score, PR-AUC, ROC-AUC and false-positive rate are also relevant.

The dataset contains process sensor measurements and pass/fail labels. The available experiments do not establish that the dataset represents current production conditions or other semiconductor facilities.

## 4. Models and Configuration

Both final artifacts use an `ExtraTreesClassifier` with the following configuration:

| Parameter | Value |
|---|---|
| `n_estimators` | 300 |
| `max_features` | `sqrt` |
| `min_samples_leaf` | 2 |
| `class_weight` | `balanced` |
| `random_state` | 42 |
| `n_jobs` | -1 |

### 4.1 Top200

- Feature-selection method: mutual information.
- Selected features in final artifact: 200.
- Inference threshold: 0.14.
- Role: primary predictive candidate based on the repeated nested-CV ranking metrics.

### 4.2 Consensus80

- Feature-selection method: stability-based consensus selection.
- Fold selection rule: selected in at least four of five inner folds.
- Selected features in final full-development-data artifact: 142.
- Inference threshold: 0.16.
- Role: compact alternative.

**Feature-count clarification:** Experiment 22 reported a mean of approximately 116.7 selected features for Consensus80 across its outer validation runs. The final artifact was refitted using the complete development dataset and selected 142 sensors. These are different quantities and should not be conflated.

## 5. Preprocessing and Inference

The saved artifacts include the preprocessing objects and classifier.

The inference sequence is:

1. Accept raw input with 590 sensor columns.
2. Apply the saved median imputer.
3. Apply the saved variance filter.
4. Map the selected original sensor indices to the transformed feature matrix.
5. Obtain the classifier's predicted FAIL probability.
6. Compare that score with the model's stored threshold.
7. Return PASS or FAIL.

Missing sensor values are handled by median imputation. Infinite input values are rejected by the supplied prediction interface.

The current command-line interface is `predict_secom.py`. It accepts CSV or whitespace-delimited input and expects 590 raw sensor columns. Input column order must match the original SECOM sensor-feature order.

## 6. Validation Results

Experiment 22 used repeated stratified nested cross-validation. The following values are the reported mean metrics:

| Metric | Top200 | Consensus80 |
|---|---:|---:|
| PR-AUC | 0.203078 | 0.190079 |
| ROC-AUC | 0.739409 | 0.730927 |
| Precision | 0.170865 | 0.169363 |
| Recall | 0.385238 | 0.375714 |
| F1-score | 0.208144 | 0.221084 |
| Specificity | 0.852589 | 0.860607 |
| False Positive Rate | 0.147411 | 0.139393 |

### Interpretation

- Top200 had higher mean PR-AUC and ROC-AUC in Experiment 22.
- Consensus80 had higher mean F1-score and lower mean false-positive rate.
- The two models exhibit different trade-offs; neither dominates every metric.
- The reported precision and recall show that classification errors remain material.

These results are repeated cross-validation estimates, not performance on an independent external test dataset. Repeated outer folds overlap, so the reported standard deviations are descriptive and should not be treated as independent-sample confidence intervals.

## 7. Thresholds and Decision Trade-offs

The final artifact thresholds are:

| Model | Threshold |
|---|---:|
| Top200 | 0.14 |
| Consensus80 | 0.16 |

These thresholds are the medians of validation-selected thresholds from Experiment 22. They are not independently calibrated operating points.

Changing a threshold changes the balance between false positives and false negatives. A lower threshold will generally classify more samples as FAIL; the practical operating point must be chosen using the actual costs of missed defects and unnecessary process investigations.

Before operational use, thresholds should be re-evaluated on representative, independent data and reviewed with manufacturing-domain experts.

## 8. Limitations and Risks

1. **Limited dataset size:** The dataset contains 1,567 records and may not represent the full diversity of manufacturing conditions.
2. **Class imbalance:** Only about 6.64% of samples are FAIL, which complicates reliable detection.
3. **External validation:** No independent external dataset has yet been evaluated.
4. **Process drift:** Sensor distributions and defect mechanisms may change over time, reducing model performance.
5. **Calibration:** Predicted scores have not been established as calibrated defect probabilities.
6. **False positives and false negatives:** Both error types can have substantial operational costs.
7. **Feature interpretation:** Feature importance and selection indicate predictive associations, not causal mechanisms.
8. **Data representativeness:** Results on this dataset should not be assumed to transfer to another fab, toolset, product or process generation.
9. **Final refit:** The final artifacts were trained using all available development data. Their predictions on those same records are not unbiased test results.

## 9. Fairness, Safety and Human Oversight

This is an industrial process-data model rather than a model of individual people. Nevertheless, dataset representativeness, measurement quality and systematic differences between tools or process conditions remain important.

The model should be used only as a decision-support research tool. A qualified human should review any result before it informs a manufacturing action. Production deployment would require independent validation, monitoring, change control, fail-safe procedures and formal approval by the responsible engineering organisation.

## 10. Artifacts and Reproducibility

Final model files:

- `models/secom_top200_final.joblib`
- `models/secom_consensus80_final.joblib`

Experiment 24 manifest:

- `results/experiment24_model_manifest.json`

The manifest records model metadata, selected sensor indices, thresholds and SHA-256 hashes.

Integrity and inference test:

- `results/experiment25_inference_smoke_test.csv`

Prediction-interface demonstration:

- `results/experiment26_demo_predictions.csv`

The inference smoke test verifies that the artifacts load and produce outputs. It does not establish independent predictive accuracy.

## 11. Reproduction

Activate the project's virtual environment:

```bash
source .venv/bin/activate
```

Run both models:

```bash
python predict_secom.py \
  --input data/raw/secom/secom.data \
  --model both \
  --output results/predictions.csv
```

The input must contain 590 raw sensor columns in the expected SECOM feature order.

## 12. Model Status

**Status:** Research prototype.

Completed:
- Model development and comparison.
- Repeated nested-CV evaluation.
- Final full-development-data model fitting.
- Artifact integrity checks.
- Reusable inference interface.

Outstanding before any production consideration:
- Independent external validation.
- Evaluation on current and representative manufacturing data.
- Probability calibration assessment.
- Operating-threshold selection based on documented error costs.
- Process-drift monitoring and retraining strategy.
- Manufacturing engineering and quality-system review.

---

**Project:** AI-Driven Semiconductor Defect Prediction
**Dataset:** UCI SECOM
**Models:** Top200 ExtraTrees and Consensus80 ExtraTrees
**Scope:** Research and reproducible inference demonstration
