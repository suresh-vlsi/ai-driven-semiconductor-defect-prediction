import os
import time
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix
)

SEED = 42
ROOT = os.path.expanduser("~/amd_research")
DATA = ROOT + "/data/raw/secom"

X = np.loadtxt(DATA + "/secom.data")
labels = np.loadtxt(DATA + "/secom_labels.data", usecols=0)
y = (labels == 1).astype(int)

idx = np.arange(len(y))
train_idx, temp_idx = train_test_split(
    idx, test_size=0.30, random_state=SEED, stratify=y
)
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50,
    random_state=SEED, stratify=y[temp_idx]
)

X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

# Imputation and scaling are fitted only on training data.
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)
X_test = imputer.transform(X_test)

# Remove constant features.
keep = np.std(X_train, axis=0) > 1e-12
X_train, X_val, X_test = (
    X_train[:, keep], X_val[:, keep], X_test[:, keep]
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(
        C=0.1, class_weight="balanced",
        max_iter=3000, random_state=SEED
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_features="sqrt",
        min_samples_leaf=2, class_weight="balanced_subsample",
        random_state=SEED, n_jobs=-1
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300, max_features="sqrt",
        min_samples_leaf=2, class_weight="balanced",
        random_state=SEED, n_jobs=-1
    )
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    start = time.perf_counter()

    model.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    val_prob = model.predict_proba(X_val)[:, 1]

    # Select threshold using validation data only.
    thresholds = np.linspace(0.05, 0.95, 91)
    scores = [
        f1_score(y_val, val_prob >= t, zero_division=0)
        for t in thresholds
    ]

    threshold = float(thresholds[np.argmax(scores)])

    test_prob = model.predict_proba(X_test)[:, 1]
    pred = (test_prob >= threshold).astype(int)

    result = {
        "model": name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, test_prob),
        "pr_auc": average_precision_score(y_test, test_prob),
        "time": elapsed,
        "cm": confusion_matrix(y_test, pred)
    }
    results.append(result)

    print("Threshold:", threshold)
    for metric in ["accuracy", "precision", "recall", "f1",
                   "roc_auc", "pr_auc"]:
        print(f"{metric}: {result[metric]:.4f}")

    print("Confusion matrix:")
    print(result["cm"])
    print(f"Training time: {elapsed:.2f}s")

print("\nEXPERIMENT 02 SUMMARY")
print("=" * 70)
print(f"{'Model':22} {'Precision':>10} {'Recall':>9} "
      f"{'F1':>9} {'PR-AUC':>9}")

for r in results:
    print(f"{r['model']:22} {r['precision']:10.4f} "
          f"{r['recall']:9.4f} {r['f1']:9.4f} "
          f"{r['pr_auc']:9.4f}")

os.makedirs(ROOT + "/results", exist_ok=True)
np.savez(
    ROOT + "/results/experiment02_results.npz",
    models=np.array([r["model"] for r in results]),
    precision=np.array([r["precision"] for r in results]),
    recall=np.array([r["recall"] for r in results]),
    f1=np.array([r["f1"] for r in results]),
    pr_auc=np.array([r["pr_auc"] for r in results])
)

print("\nResults saved successfully.")
