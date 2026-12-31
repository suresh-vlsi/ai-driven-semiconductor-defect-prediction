import os
import json
import hashlib
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn

BASE = os.path.expanduser("~/research_restore/amd_research")
RESULTS = os.path.join(BASE, "results")
DATA = os.path.join(BASE, "data/raw/secom")

os.makedirs(RESULTS, exist_ok=True)

print("=" * 70)
print("EXPERIMENT 21: FINAL MODEL SELECTION AND RESEARCH FREEZE")
print("=" * 70)

def load_archive(filename):
    path = os.path.join(RESULTS, filename)
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}

nested = load_archive("experiment10_repeated_nested_cv.npz")
threshold = load_archive("experiment12_threshold_analysis.npz")

records = []

for config in ["top200", "consensus80"]:
    for metric in ["pr_auc", "roc_auc"]:
        values = nested[f"{config}_{metric}"]
        records.append({
            "experiment": 10,
            "configuration": config,
            "metric": metric,
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "evaluations": len(values)
        })

    for metric in [
        "pr_auc", "roc_auc", "precision", "recall",
        "f1", "specificity", "fpr", "threshold"
    ]:
        values = threshold[f"{config}_{metric}"]
        records.append({
            "experiment": 12,
            "configuration": config,
            "metric": metric,
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
            "evaluations": len(values)
        })

summary = pd.DataFrame(records)
summary_path = os.path.join(
    RESULTS, "experiment21_model_selection_metrics.csv"
)
summary.to_csv(summary_path, index=False)

def metric_value(experiment, config, metric):
    row = summary[
        (summary.experiment == experiment) &
        (summary.configuration == config) &
        (summary.metric == metric)
    ].iloc[0]
    return {
        "mean": float(row["mean"]),
        "std": float(row["std"])
    }

# Dataset and source integrity hashes
hashes = {}
for filename in [
    "secom.data",
    "secom_labels.data",
    "experiment10.py",
    "experiment12.py"
]:
    path = (
        os.path.join(DATA, filename)
        if filename.startswith("secom")
        else os.path.join(BASE, filename)
    )
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    hashes[filename] = digest.hexdigest()

freeze = {
    "experiment": 21,
    "title": "Final Model Selection and Research Freeze",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "dataset": "UCI SECOM",
    "primary_candidate": {
        "configuration": "Top-200 Mutual Information + Extra Trees",
        "features": 200,
        "model": "ExtraTreesClassifier",
        "parameters": {
            "n_estimators": 300,
            "max_features": "sqrt",
            "min_samples_leaf": 2,
            "class_weight": "balanced"
        },
        "threshold_policy": "Select threshold by validation F1",
        "evidence": {
            "experiment10_pr_auc": metric_value(10, "top200", "pr_auc"),
            "experiment10_roc_auc": metric_value(10, "top200", "roc_auc"),
            "experiment12_pr_auc": metric_value(12, "top200", "pr_auc"),
            "experiment12_roc_auc": metric_value(12, "top200", "roc_auc"),
            "experiment12_precision": metric_value(12, "top200", "precision"),
            "experiment12_recall": metric_value(12, "top200", "recall"),
            "experiment12_f1": metric_value(12, "top200", "f1")
        }
    },
    "compact_alternative": {
        "configuration": "Consensus-80",
        "evidence": {
            "experiment10_pr_auc": metric_value(10, "consensus80", "pr_auc"),
            "experiment10_roc_auc": metric_value(10, "consensus80", "roc_auc"),
            "experiment12_pr_auc": metric_value(12, "consensus80", "pr_auc"),
            "experiment12_roc_auc": metric_value(12, "consensus80", "roc_auc"),
            "experiment12_f1": metric_value(12, "consensus80", "f1")
        }
    },
    "methodological_limitations": [
        "Repeated cross-validation test folds overlap across repeats.",
        "Experiment 10 inner-fold preprocessing is not independently refitted inside every inner fold.",
        "Experiment 12 fits the model on the fit subset and uses validation data for threshold selection.",
        "No independent external test dataset has been evaluated.",
        "Experiment 18 uses a sensor list identified in earlier experiments and is exploratory."
    ],
    "software": {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__
    },
    "sha256": hashes,
    "status": "PROVISIONAL_RESEARCH_MODEL_SELECTION"
}

json_path = os.path.join(
    RESULTS, "experiment21_model_freeze.json"
)

with open(json_path, "w") as f:
    json.dump(freeze, f, indent=2)

report_path = os.path.join(
    RESULTS, "experiment21_model_selection_report.md"
)

with open(report_path, "w") as f:
    f.write("# Experiment 21 — Final Model Selection\n\n")
    f.write("## Primary candidate\n\n")
    f.write("Top-200 Mutual Information + Extra Trees.\n\n")
    f.write("## Compact alternative\n\n")
    f.write("Consensus-80 sensor configuration.\n\n")
    f.write("## Repeated nested-CV and threshold-aware results\n\n")
    f.write(summary.to_markdown(index=False))
    f.write("\n\n## Methodological limitations\n\n")
    for item in freeze["methodological_limitations"]:
        f.write(f"- {item}\n")
    f.write("\n## Decision\n\n")
    f.write(
        "Top-200 is the provisional primary predictive candidate. "
        "Consensus-80 is retained as a compact alternative. "
        "Neither is claimed to be independently validated or production-ready.\n"
    )

print("\nMODEL SELECTION SUMMARY")
print(summary.to_string(index=False))

print("\nCreated:")
print(summary_path)
print(json_path)
print(report_path)

print("\nExperiment 21 selection record created successfully.")
