import os
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.model_selection import (
    StratifiedKFold, RepeatedStratifiedKFold, train_test_split
)
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    precision_score, recall_score, f1_score,
    confusion_matrix
)

BASE = os.path.expanduser("~/amd_research")
DATA = os.path.join(BASE, "data/raw/secom")
RESULTS = os.path.join(BASE, "results")
os.makedirs(RESULTS, exist_ok=True)

X = np.loadtxt(os.path.join(DATA, "secom.data"))
labels = np.loadtxt(
    os.path.join(DATA, "secom_labels.data"),
    usecols=[0]
)
y = (labels == 1).astype(int)

TARGET_FPRS = [0.10, 0.20, 0.30]
CONFIGS = ["top200", "consensus80"]

metric_names = [
    "threshold", "validation_fpr", "recall",
    "precision", "f1", "specificity", "fpr",
    "pr_auc", "roc_auc"
]

metrics = {
    (c, f): {m: [] for m in metric_names}
    for c in CONFIGS for f in TARGET_FPRS
}

outer = RepeatedStratifiedKFold(
    n_splits=5, n_repeats=3, random_state=42
)

print("=" * 70)
print("EXPERIMENT 14: CORRECTED FPR-CONSTRAINED DETECTION")
print("=" * 70)

for run, (train_idx, test_idx) in enumerate(
    outer.split(X, y), 1
):
    print(f"\nOUTER RUN {run}/15")

    X_outer, X_test = X[train_idx], X[test_idx]
    y_outer, y_test = y[train_idx], y[test_idx]

    fit_idx, val_idx = train_test_split(
        np.arange(len(y_outer)),
        test_size=0.20,
        stratify=y_outer,
        random_state=1000 + run
    )

    X_fit, X_val = X_outer[fit_idx], X_outer[val_idx]
    y_fit, y_val = y_outer[fit_idx], y_outer[val_idx]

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

    mi = mutual_info_classif(
        X_fit, y_fit, random_state=42
    )
    mi = np.nan_to_num(mi, nan=0.0)

    top200 = valid[np.argsort(mi)[-200:]]

    # Inner stability selection
    inner = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=2000 + run
    )

    frequency = np.zeros(X.shape[1], dtype=int)

    for inner_train, _ in inner.split(X_fit, y_fit):
        scores = mutual_info_classif(
            X_fit[inner_train],
            y_fit[inner_train],
            random_state=42
        )
        scores = np.nan_to_num(scores, nan=0.0)

        selected = valid[np.argsort(scores)[-200:]]
        frequency[selected] += 1

    consensus80 = np.intersect1d(
        np.where(frequency >= 4)[0], valid
    )

    groups = {
        "top200": top200,
        "consensus80": consensus80
    }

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

        test_prob = model.predict_proba(
            X_test_imp[:, positions]
        )[:, 1]

        # Include a threshold just above the maximum score
        # to represent the all-negative classifier.
        thresholds = np.unique(np.concatenate([
            val_prob,
            [np.nextafter(val_prob.max(), np.inf)]
        ]))

        # Evaluate validation FPR for every candidate.
        validation_fprs = []

        for threshold in thresholds:
            val_pred = (val_prob >= threshold).astype(int)

            tn_v, fp_v, _, _ = confusion_matrix(
                y_val, val_pred, labels=[0, 1]
            ).ravel()

            validation_fprs.append(
                fp_v / (fp_v + tn_v)
            )

        validation_fprs = np.array(validation_fprs)

        for target_fpr in TARGET_FPRS:

            eligible = np.where(
                validation_fprs <= target_fpr + 1e-12
            )[0]

            # Lowest eligible threshold maximizes validation recall
            # while satisfying the FPR constraint.
            if len(eligible):
                chosen = eligible[0]
            else:
                chosen = len(thresholds) - 1

            threshold = float(thresholds[chosen])
            achieved_val_fpr = float(
                validation_fprs[chosen]
            )

            pred = (test_prob >= threshold).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_test, pred, labels=[0, 1]
            ).ravel()

            specificity = tn / (tn + fp) if tn + fp else 0
            test_fpr = fp / (fp + tn) if fp + tn else 0

            values = {
                "threshold": threshold,
                "validation_fpr": achieved_val_fpr,
                "recall": recall_score(
                    y_test, pred, zero_division=0
                ),
                "precision": precision_score(
                    y_test, pred, zero_division=0
                ),
                "f1": f1_score(
                    y_test, pred, zero_division=0
                ),
                "specificity": specificity,
                "fpr": test_fpr,
                "pr_auc": average_precision_score(
                    y_test, test_prob
                ),
                "roc_auc": roc_auc_score(
                    y_test, test_prob
                )
            }

            for key, value in values.items():
                metrics[(config, target_fpr)][key].append(value)

            print(
                f"{config:12s} MaxValFPR={target_fpr:.0%} "
                f"Threshold={threshold:.4f} "
                f"ValFPR={achieved_val_fpr:.3f} "
                f"TestRecall={values['recall']:.3f} "
                f"Precision={values['precision']:.3f} "
                f"TestFPR={test_fpr:.3f}"
            )

print("\n" + "=" * 70)
print("EXPERIMENT 14: CORRECTED FINAL SUMMARY")
print("=" * 70)

for config in CONFIGS:
    print(f"\n{config.upper()}")

    for target_fpr in TARGET_FPRS:
        print(f"\nMaximum validation FPR: {target_fpr:.0%}")

        for key, values in metrics[(config, target_fpr)].items():
            arr = np.array(values)

            print(
                f"{key:15s}: "
                f"{arr.mean():.4f} +/- {arr.std(ddof=1):.4f}"
            )

save = {}

for (config, target_fpr), values in metrics.items():
    tag = f"{config}_maxfpr_{int(target_fpr*100)}"

    for key, arr in values.items():
        save[f"{tag}_{key}"] = np.array(arr)

output = os.path.join(
    RESULTS, "experiment14_fpr_constrained_corrected.npz"
)

np.savez_compressed(output, **save)

print("\nSaved:", output)
print("CORRECTED EXPERIMENT 14 COMPLETED")
