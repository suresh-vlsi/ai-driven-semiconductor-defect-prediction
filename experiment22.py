import os
import json
import hashlib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split
)
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE = os.path.expanduser("~/research_restore/amd_research")
DATA = os.path.join(BASE, "data/raw/secom")
RESULTS = os.path.join(BASE, "results")
os.makedirs(RESULTS, exist_ok=True)

SEED = 42
OUTER_SPLITS = 5
OUTER_REPEATS = 3
INNER_SPLITS = 5
TOP_K = 200
CONSENSUS_MIN_FREQUENCY = 4
THRESHOLDS = np.linspace(0.05, 0.95, 91)

print("=" * 76)
print("EXPERIMENT 22: STRICT NESTED VALIDATION")
print("=" * 76)

X = np.loadtxt(os.path.join(DATA, "secom.data"))
labels = np.loadtxt(
    os.path.join(DATA, "secom_labels.data"),
    usecols=[0]
)
y = (labels == 1).astype(int)

print("Dataset:", X.shape)
print("Pass:", int((y == 0).sum()))
print("Fail:", int((y == 1).sum()))

def preprocess_fit_transform(X_fit, X_other):
    """Fit preprocessing only on X_fit."""
    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )
    A = imputer.fit_transform(X_fit)
    B = imputer.transform(X_other)

    variance = VarianceThreshold(threshold=1e-12)
    A = variance.fit_transform(A)
    B = variance.transform(B)

    original_indices = np.flatnonzero(variance.get_support())
    return A, B, original_indices

def mutual_information_selection(X_fit, y_fit, original_indices):
    scores = mutual_info_classif(
        X_fit,
        y_fit,
        random_state=SEED
    )
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    k = min(TOP_K, X_fit.shape[1])
    positions = np.argsort(scores)[-k:]
    return original_indices[positions]

def make_model(seed):
    return ExtraTreesClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1
    )

outer_cv = RepeatedStratifiedKFold(
    n_splits=OUTER_SPLITS,
    n_repeats=OUTER_REPEATS,
    random_state=SEED
)

records = []

for run, (outer_train_idx, outer_test_idx) in enumerate(
    outer_cv.split(X, y), start=1
):
    print(f"\nOuter evaluation {run}/{OUTER_SPLITS * OUTER_REPEATS}")

    X_outer = X[outer_train_idx]
    y_outer = y[outer_train_idx]
    X_test_raw = X[outer_test_idx]
    y_test = y[outer_test_idx]

    # Reserve validation data for threshold selection.
    fit_idx, val_idx = train_test_split(
        np.arange(len(y_outer)),
        test_size=0.20,
        stratify=y_outer,
        random_state=1000 + run
    )

    X_fit_raw = X_outer[fit_idx]
    X_val_raw = X_outer[val_idx]
    y_fit = y_outer[fit_idx]
    y_val = y_outer[val_idx]

    # Outer-fit preprocessing. Validation and test are never used to fit it.
    X_fit, X_val, valid_indices = preprocess_fit_transform(
        X_fit_raw, X_val_raw
    )

    # Apply the same fitted preprocessing to outer test data.
    # Reconstruct transformations using a fit-only helper.
    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )
    imputer.fit(X_fit_raw)
    X_test_imp = imputer.transform(X_test_raw)

    variance = VarianceThreshold(threshold=1e-12)
    variance.fit(imputer.transform(X_fit_raw))
    X_test = variance.transform(X_test_imp)

    # Top-200 selection, fitted only on the model-fitting subset.
    top200 = mutual_information_selection(
        X_fit, y_fit, valid_indices
    )

    # Strict inner stability: each inner fold independently fits
    # imputation, variance filtering and mutual-information selection.
    inner_cv = StratifiedKFold(
        n_splits=INNER_SPLITS,
        shuffle=True,
        random_state=2000 + run
    )

    frequency = np.zeros(X.shape[1], dtype=int)

    for inner_train_idx, _ in inner_cv.split(X_fit_raw, y_fit):
        Xi_raw = X_fit_raw[inner_train_idx]
        yi = y_fit[inner_train_idx]

        Xi, _, inner_original_indices = preprocess_fit_transform(
            Xi_raw, Xi_raw
        )

        selected_inner = mutual_information_selection(
            Xi, yi, inner_original_indices
        )
        frequency[selected_inner] += 1

    consensus80 = np.flatnonzero(
        frequency >= CONSENSUS_MIN_FREQUENCY
    )

    # A selected feature must also survive preprocessing on the full
    # outer-fit partition used to train the corresponding estimator.
    consensus80 = np.intersect1d(consensus80, valid_indices)

    configurations = {
        "Top200": top200,
        "Consensus80": consensus80
    }

    for name, selected in configurations.items():
        if len(selected) == 0:
            raise RuntimeError(f"No features selected for {name}")

        positions = np.searchsorted(valid_indices, selected)

        model = make_model(SEED + run)
        model.fit(X_fit[:, positions], y_fit)

        val_prob = model.predict_proba(
            X_val[:, positions]
        )[:, 1]

        f1_values = [
            f1_score(y_val, val_prob >= t, zero_division=0)
            for t in THRESHOLDS
        ]

        # np.argmax deterministically selects the first threshold
        # in case of tied validation F1.
        best_threshold = float(
            THRESHOLDS[int(np.argmax(f1_values))]
        )

        test_prob = model.predict_proba(
            X_test[:, positions]
        )[:, 1]

        test_pred = (test_prob >= best_threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, test_pred, labels=[0, 1]
        ).ravel()

        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0

        row = {
            "run": run,
            "configuration": name,
            "n_features": int(len(selected)),
            "threshold": best_threshold,
            "validation_f1": float(max(f1_values)),
            "PR_AUC": average_precision_score(y_test, test_prob),
            "ROC_AUC": roc_auc_score(y_test, test_prob),
            "precision": precision_score(
                y_test, test_pred, zero_division=0
            ),
            "recall": recall_score(
                y_test, test_pred, zero_division=0
            ),
            "F1": f1_score(
                y_test, test_pred, zero_division=0
            ),
            "specificity": specificity,
            "FPR": fpr,
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        }
        records.append(row)

        print(
            f"{name:12s} | Features={len(selected):3d} "
            f"| Threshold={best_threshold:.2f} "
            f"| PR-AUC={row['PR_AUC']:.4f} "
            f"| ROC-AUC={row['ROC_AUC']:.4f} "
            f"| Recall={row['recall']:.4f} "
            f"| F1={row['F1']:.4f} "
            f"| FPR={row['FPR']:.4f}"
        )

df = pd.DataFrame(records)

csv_path = os.path.join(
    RESULTS, "experiment22_strict_nested_cv.csv"
)
df.to_csv(csv_path, index=False)

metrics = [
    "PR_AUC", "ROC_AUC", "precision", "recall",
    "F1", "specificity", "FPR", "threshold",
    "validation_f1", "n_features"
]

summary = df.groupby("configuration")[metrics].agg(["mean", "std"])

summary_path = os.path.join(
    RESULTS, "experiment22_strict_nested_cv_summary.csv"
)
summary.to_csv(summary_path)

print("\n" + "=" * 76)
print("EXPERIMENT 22 SUMMARY")
print("=" * 76)
print(summary.to_string())

# Hash the exact experiment source and dataset inputs.
hashes = {}
for path in [
    os.path.join(BASE, "experiment22.py"),
    os.path.join(DATA, "secom.data"),
    os.path.join(DATA, "secom_labels.data")
]:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    hashes[os.path.relpath(path, BASE)] = digest.hexdigest()

metadata = {
    "experiment": 22,
    "name": "Strict nested validation",
    "outer_cv": "RepeatedStratifiedKFold",
    "outer_splits": OUTER_SPLITS,
    "outer_repeats": OUTER_REPEATS,
    "inner_cv": "StratifiedKFold",
    "inner_splits": INNER_SPLITS,
    "threshold_selection": "Maximum validation F1",
    "threshold_grid": THRESHOLDS.tolist(),
    "feature_selection": {
        "top_k": TOP_K,
        "consensus_frequency_minimum": CONSENSUS_MIN_FREQUENCY
    },
    "model": {
        "type": "ExtraTreesClassifier",
        "n_estimators": 300,
        "max_features": "sqrt",
        "min_samples_leaf": 2,
        "class_weight": "balanced"
    },
    "limitations": [
        "Repeated outer test folds overlap across repeats.",
        "The fit/validation split means each model is trained on less than the full outer training partition.",
        "No independent external dataset is available in this experiment."
    ],
    "sha256": hashes
}

metadata_path = os.path.join(
    RESULTS, "experiment22_metadata.json"
)
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=2)

print("\nSaved files:")
print(csv_path)
print(summary_path)
print(metadata_path)
print("\nEXPERIMENT 22 COMPLETED")
