import os
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.model_selection import (
    StratifiedKFold, RepeatedStratifiedKFold, train_test_split
)
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    average_precision_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)

BASE = os.path.expanduser("~/amd_research")
DATA = os.path.join(BASE, "data/raw/secom")
RESULTS = os.path.join(BASE, "results")

X = np.loadtxt(os.path.join(DATA, "secom.data"))
labels = np.loadtxt(
    os.path.join(DATA, "secom_labels.data"), usecols=[0]
)
y = (labels == 1).astype(int)

CONFIGS = ["top200", "consensus80"]

metrics = {
    c: {m: [] for m in [
        "pr_auc", "roc_auc", "precision", "recall",
        "f1", "specificity", "fpr", "threshold"
    ]}
    for c in CONFIGS
}

outer = RepeatedStratifiedKFold(
    n_splits=5, n_repeats=3, random_state=42
)

print("=" * 65)
print("EXPERIMENT 12: THRESHOLD-AWARE DEFECT DETECTION")
print("=" * 65)

for run, (train_idx, test_idx) in enumerate(outer.split(X, y), 1):

    X_outer, X_test = X[train_idx], X[test_idx]
    y_outer, y_test = y[train_idx], y[test_idx]

    # Split outer training data for threshold selection
    fit_idx, val_idx = train_test_split(
        np.arange(len(y_outer)),
        test_size=0.20,
        stratify=y_outer,
        random_state=1000 + run
    )

    X_fit, X_val = X_outer[fit_idx], X_outer[val_idx]
    y_fit, y_val = y_outer[fit_idx], y_outer[val_idx]

    # Fit preprocessing on model-fitting subset only
    imputer = SimpleImputer(
        strategy="median", keep_empty_features=True
    )
    X_fit = imputer.fit_transform(X_fit)
    X_val = imputer.transform(X_val)
    X_test_imp = imputer.transform(X_test)

    variance = VarianceThreshold(1e-12)
    X_fit = variance.fit_transform(X_fit)
    X_val = variance.transform(X_val)
    X_test_imp = variance.transform(X_test_imp)

    valid = np.where(variance.get_support())[0]

    # Feature selection on model-fitting subset only
    mi = mutual_info_classif(
        X_fit, y_fit, random_state=42
    )
    mi = np.nan_to_num(mi, nan=0.0)

    top200 = valid[np.argsort(mi)[-200:]]

    # Inner stability analysis on model-fitting subset
    inner = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=2000 + run
    )

    freq = np.zeros(X.shape[1], dtype=int)

    for inner_train, _ in inner.split(X_fit, y_fit):

        Xi = X_fit[inner_train]
        yi = y_fit[inner_train]

        scores = mutual_info_classif(
            Xi, yi, random_state=42
        )
        scores = np.nan_to_num(scores, nan=0.0)

        selected = valid[np.argsort(scores)[-200:]]
        freq[selected] += 1

    consensus80 = np.where(freq >= 4)[0]
    consensus80 = np.intersect1d(consensus80, valid)

    groups = {
        "top200": top200,
        "consensus80": consensus80
    }

    print(f"\nRun {run}/15")

    for config, selected in groups.items():

        positions = np.searchsorted(valid, selected)

        model = ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42 + run,
            n_jobs=-1
        )

        model.fit(X_fit[:, positions], y_fit)

        val_prob = model.predict_proba(
            X_val[:, positions]
        )[:, 1]

        # Select threshold by maximum validation F1
        thresholds = np.linspace(0.05, 0.95, 91)

        f1_values = [
            f1_score(
                y_val, val_prob >= t, zero_division=0
            )
            for t in thresholds
        ]

        best_threshold = float(
            thresholds[np.argmax(f1_values)]
        )

        test_prob = model.predict_proba(
            X_test_imp[:, positions]
        )[:, 1]

        pred = (test_prob >= best_threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).ravel()

        specificity = tn / (tn + fp) if tn + fp else 0
        fpr = fp / (fp + tn) if fp + tn else 0

        values = {
            "pr_auc": average_precision_score(y_test, test_prob),
            "roc_auc": roc_auc_score(y_test, test_prob),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "specificity": specificity,
            "fpr": fpr,
            "threshold": best_threshold
        }

        for key, value in values.items():
            metrics[config][key].append(value)

        print(
            f"{config:12s} Features={len(selected):3d} "
            f"Threshold={best_threshold:.2f} "
            f"PR-AUC={values['pr_auc']:.4f} "
            f"Precision={values['precision']:.3f} "
            f"Recall={values['recall']:.3f} "
            f"F1={values['f1']:.3f} "
            f"FPR={values['fpr']:.3f}"
        )

print("\n" + "=" * 65)
print("EXPERIMENT 12: FINAL METRICS")
print("=" * 65)

for config in CONFIGS:
    print(f"\n{config.upper()}")

    for key, values in metrics[config].items():
        arr = np.array(values)
        print(f"{key:12s}: {arr.mean():.4f} +/- {arr.std(ddof=1):.4f}")

save = {}

for config in CONFIGS:
    for key, values in metrics[config].items():
        save[f"{config}_{key}"] = np.array(values)

output = os.path.join(RESULTS, "experiment12_threshold_analysis.npz")
np.savez_compressed(output, **save)

print("\nSaved:", output)
print("EXPERIMENT 12 COMPLETED")
