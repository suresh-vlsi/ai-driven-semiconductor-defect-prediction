import os
import time
import numpy as np

from sklearn.model_selection import StratifiedKFold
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

feature_counts = ["all", 25, 50, 100, 200]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = {}

print("EXPERIMENT 05: SENSOR FEATURE SELECTION")
print("=======================================")

for k in feature_counts:
    ap_scores = []
    roc_scores = []
    start_time = time.perf_counter()

    print(f"\nTesting feature count: {k}")

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), 1
    ):
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),

            ("variance", VarianceThreshold(
                threshold=1e-12
            )),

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
                random_state=42 + fold,
                n_jobs=-1
            ))
        ])

        pipeline.fit(X[train_idx], y[train_idx])

        probabilities = pipeline.predict_proba(
            X[val_idx]
        )[:, 1]

        ap = average_precision_score(
            y[val_idx], probabilities
        )

        roc = roc_auc_score(
            y[val_idx], probabilities
        )

        ap_scores.append(ap)
        roc_scores.append(roc)

        print(
            f"Fold {fold}: "
            f"PR-AUC={ap:.4f} | ROC-AUC={roc:.4f}"
        )

    results[k] = {
        "ap": ap_scores,
        "roc": roc_scores,
        "time": time.perf_counter() - start_time
    }

    print(
        f"Mean PR-AUC: {np.mean(ap_scores):.4f} "
        f"+/- {np.std(ap_scores):.4f}"
    )

    print(
        f"Mean ROC-AUC: {np.mean(roc_scores):.4f} "
        f"+/- {np.std(roc_scores):.4f}"
    )

print("\nFINAL EXPERIMENT 05 COMPARISON")
print("=" * 65)
print(f"{'Features':>10} {'Mean PR-AUC':>14} "
      f"{'Std PR-AUC':>12} {'Mean ROC-AUC':>14}")

for k, r in results.items():
    name = str(k)
    print(
        f"{name:>10} "
        f"{np.mean(r['ap']):14.4f} "
        f"{np.std(r['ap']):12.4f} "
        f"{np.mean(r['roc']):14.4f}"
    )

os.makedirs(ROOT + "/results", exist_ok=True)

np.savez(
    ROOT + "/results/experiment05_feature_selection.npz",
    feature_counts=np.array(
        [str(k) for k in results]
    ),
    pr_auc=np.array(
        [r["ap"] for r in results.values()]
    ),
    roc_auc=np.array(
        [r["roc"] for r in results.values()]
    )
)

print("\nExperiment 05 results saved.")
