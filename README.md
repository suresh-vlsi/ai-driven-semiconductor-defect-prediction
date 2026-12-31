# AI-Driven Semiconductor Defect Prediction

An AI/ML research project focused on semiconductor manufacturing defect prediction using the UCI SECOM dataset.

## 1. Research Objectives

- Develop machine-learning models for semiconductor defect prediction.
- Analyse semiconductor process sensor data.
- Handle missing sensor measurements.
- Investigate feature selection and sensor stability.
- Compare predictive performance and compact sensor configurations.
- Evaluate threshold-dependent defect classification.
- Build reusable model artifacts and an inference interface.

## 2. Dataset

**Dataset:** UCI SECOM – Semiconductor Manufacturing Dataset

| Attribute | Value |
|---|---:|
| Total samples | 1,567 |
| Sensor features | 590 |
| PASS samples | 1,463 |
| FAIL samples | 104 |
| Missing values | 41,951 |
| FAIL prevalence | 6.64% |

## 3. Research Pipeline

The project includes 26 experimental stages:

1. Neural-network baseline.
2. Classical ML comparison.
3. Threshold analysis.
4. Stratified cross-validation.
5. Mutual information feature selection.
6. Repeated cross-validation.
7. Sensor stability analysis.
8. Consensus sensor selection.
9. Nested cross-validation.
10. Repeated nested cross-validation.
11. Paired model comparison.
12. Threshold-aware evaluation.
13. Recall-constrained detection.
14. FPR-constrained evaluation.
15. Permutation feature importance.
16. Sensor correlation analysis.
17. Sensor redundancy reduction.
18. Repeated sensor-reduction evaluation.
19. Paired sensor-reduction comparison.
20. Reproducibility audit.
21. Final model selection.
22. Strict nested validation.
23. Paired final model comparison.
24. Final model training.
25. Artifact integrity testing.
26. Reusable prediction interface.

## 4. Final Model Candidates

### Model A: Top200 ExtraTrees

- Feature selection: Mutual Information.
- Selected features: 200.
- Estimators: 300.
- Maximum features: sqrt.
- Minimum samples per leaf: 2.
- Class weighting: Balanced.
- Random seed: 42.
- Inference threshold: 0.14.

**Role:** Primary predictive candidate.

### Model B: Consensus80 ExtraTrees

- Feature selection: Stability-based consensus.
- Stability criterion: Selected in at least four of five folds.
- Final selected features: 142.
- Estimators: 300.
- Maximum features: sqrt.
- Minimum samples per leaf: 2.
- Class weighting: Balanced.
- Random seed: 42.
- Inference threshold: 0.16.

**Role:** Compact alternative.

## 5. Strict Nested Validation Results

Experiment 22 used repeated stratified nested cross-validation.

| Metric | Top200 | Consensus80 |
|---|---:|---:|
| PR-AUC | 0.203078 | 0.190079 |
| ROC-AUC | 0.739409 | 0.730927 |
| Precision | 0.170865 | 0.169363 |
| Recall | 0.385238 | 0.375714 |
| F1-score | 0.208144 | 0.221084 |
| Specificity | 0.852589 | 0.860607 |
| False Positive Rate | 0.147411 | 0.139393 |
| Mean selected features | 200 | 116.7 |

Top200 achieved stronger mean PR-AUC and ROC-AUC. Consensus80 achieved higher mean F1 and lower mean FPR.

The final Consensus80 artifact selected 142 sensors when feature selection was recomputed using all development data.

These are repeated-CV estimates, not independent external test results. Repeated folds overlap and should not be treated as independent observations for formal statistical inference.

## 6. Final Model Artifacts

Stored in the `models/` directory:

- `secom_top200_final.joblib`
- `secom_consensus80_final.joblib`

Model manifest:

`results/experiment24_model_manifest.json`

It contains model metadata, selected sensor indices, thresholds and SHA-256 hashes.

## 7. Prediction Interface

The project includes `predict_secom.py`.

Activate the virtual environment:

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

Run Top200:

```bash
python predict_secom.py \
  --input data/raw/secom/secom.data \
  --model top200 \
  --output results/top200_predictions.csv
```

Run Consensus80:

```bash
python predict_secom.py \
  --input data/raw/secom/secom.data \
  --model consensus80 \
  --output results/consensus80_predictions.csv
```

Input must contain 590 raw sensor columns. Missing values are handled by the saved preprocessing pipeline.

## 8. Reproducibility and Integrity

Completed checks include:

- Dataset shape and label integrity.
- Experiment script compilation.
- Result archive integrity.
- Final model artifact generation.
- SHA-256 verification.
- Preprocessing pipeline verification.
- Sensor index mapping verification.
- Inference smoke testing.
- Prediction interface testing.

Important outputs:

- `results/experiment24_model_manifest.json`
- `results/experiment25_inference_smoke_test.csv`
- `results/experiment26_demo_predictions.csv`

## 9. Project Structure

```text
amd_research/
├── data/
│   └── raw/
│       └── secom/
├── models/
│   ├── secom_mlp.pt
│   ├── secom_preprocessing.npz
│   ├── secom_top200_final.joblib
│   └── secom_consensus80_final.joblib
├── results/
├── backups/
├── experiment*.py
├── predict_secom.py
├── requirements.txt
├── MODEL_CARD.md
├── README.md
└── .gitignore
```

## 10. Limitations

- The dataset contains only 1,567 manufacturing records.
- The FAIL class represents approximately 6.64% of the dataset.
- Independent external validation remains outstanding.
- Performance may change under manufacturing process drift.
- Feature importance does not establish causality.
- Thresholds may require adjustment for different manufacturing environments.
- Final models were trained using all available development data.
- Inference smoke testing verifies software functionality, not independent predictive accuracy.

## 11. Intended Use

- Academic research.
- Semiconductor manufacturing data analysis.
- Machine-learning experimentation.
- Sensor feature selection research.
- Defect prediction methodology development.
- Reproducible model development and inference demonstrations.

Not intended for autonomous wafer acceptance, rejection or production process control.

## 12. Research Status

**Status:** Research prototype – model training and inference implementation completed.

**Pending:** Independent external validation, operational cost analysis, calibration assessment and production-environment evaluation.

## 13. Acknowledgements

Dataset: UCI Machine Learning Repository – SECOM Dataset.

Research direction: AI-driven semiconductor manufacturing analytics and sensor-based defect prediction.

---

**AI-Driven Semiconductor Defect Prediction**

Machine Learning | Semiconductor Manufacturing | Feature Selection | ExtraTrees | Nested Cross-Validation | Explainable AI
