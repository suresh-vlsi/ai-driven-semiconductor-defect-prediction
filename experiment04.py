import os
import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.expanduser("~/amd_research")
DATA = ROOT + "/data/raw/secom"

X = np.loadtxt(DATA + "/secom.data")
labels = np.loadtxt(DATA + "/secom_labels.data", usecols=0)
y = (labels == 1).astype(int)

cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

ap_scores = []
roc_scores = []

print("EXPERIMENT 04: 5-FOLD STRATIFIED CV")
print("===================================")

for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold(threshold=1e-12)),
        ("classifier", ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42 + fold,
            n_jobs=-1
        ))
    ])

    model.fit(X[train_idx], y[train_idx])

    prob = model.predict_proba(X[val_idx])[:, 1]

    ap = average_precision_score(y[val_idx], prob)
    roc = roc_auc_score(y[val_idx], prob)

    ap_scores.append(ap)
    roc_scores.append(roc)

    print(
        f"Fold {fold} | "
        f"Failures: {y[val_idx].sum()} | "
        f"PR-AUC: {ap:.4f} | "
        f"ROC-AUC: {roc:.4f}"
    )

print("\nCROSS-VALIDATION SUMMARY")
print("========================")
print(f"Mean PR-AUC:  {np.mean(ap_scores):.4f}")
print(f"Std PR-AUC:   {np.std(ap_scores):.4f}")
print(f"Mean ROC-AUC: {np.mean(roc_scores):.4f}")
print(f"Std ROC-AUC:  {np.std(roc_scores):.4f}")

os.makedirs(ROOT + "/results", exist_ok=True)

np.savez(
    ROOT + "/results/experiment04_cv.npz",
    pr_auc=ap_scores,
    roc_auc=roc_scores
)

print("\nCross-validation results saved.")
