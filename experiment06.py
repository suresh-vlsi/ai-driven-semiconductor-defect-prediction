import os
import time
import numpy as np

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.expanduser("~/amd_research")
DATA = ROOT + "/data/raw/secom"

X = np.loadtxt(DATA + "/secom.data")
labels = np.loadtxt(DATA + "/secom_labels.data", usecols=0)
y = (labels == 1).astype(int)

feature_counts = [50, 100, 200]

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

results = {}

print("EXPERIMENT 06: REPEATED CROSS-VALIDATION")
print("========================================")

for k in feature_counts:
    ap_scores = []
    roc_scores = []

    print(f"\nTesting top {k} features")

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(1e-12)),
            ("selection", SelectKBest(
                score_func=lambda a, b: mutual_info_classif(
                    a, b, random_state=42
                ),
                k=k
            )),
            ("classifier", ExtraTreesClassifier(
                n_estimators=300,
                max_features="sqrt",
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=100 + fold,
                n_jobs=-1
            ))
        ])

        pipeline.fit(X[train_idx], y[train_idx])
        prob = pipeline.predict_proba(X[val_idx])[:, 1]

        ap_scores.append(
            average_precision_score(y[val_idx], prob)
        )
        roc_scores.append(
            roc_auc_score(y[val_idx], prob)
        )

        print(
            f"Run {fold:02d}/15 | "
            f"PR-AUC={ap_scores[-1]:.4f} | "
            f"ROC-AUC={roc_scores[-1]:.4f}"
        )

    results[k] = {
        "ap": ap_scores,
        "roc": roc_scores
    }

print("\nFINAL COMPARISON")
print("=" * 65)
print(f"{'Features':>10} {'Mean PR-AUC':>14} "
      f"{'Std PR-AUC':>12} {'Mean ROC-AUC':>14}")

for k, r in results.items():
    print(
        f"{k:10d} "
        f"{np.mean(r['ap']):14.4f} "
        f"{np.std(r['ap']):12.4f} "
        f"{np.mean(r['roc']):14.4f}"
    )

os.makedirs(ROOT + "/results", exist_ok=True)

np.savez(
    ROOT + "/results/experiment06_repeated_cv.npz",
    feature_counts=np.array(feature_counts),
    pr_auc=np.array([results[k]["ap"] for k in feature_counts]),
    roc_auc=np.array([results[k]["roc"] for k in feature_counts])
)

print("\nExperiment 06 results saved.")
