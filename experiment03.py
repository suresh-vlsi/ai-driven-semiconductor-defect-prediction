import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix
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

imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)
X_test = imputer.transform(X_test)

keep = np.std(X_train, axis=0) > 1e-12
X_train, X_val, X_test = (
    X_train[:, keep], X_val[:, keep], X_test[:, keep]
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

model = ExtraTreesClassifier(
    n_estimators=300,
    max_features="sqrt",
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1
)

model.fit(X_train, y_train)

val_prob = model.predict_proba(X_val)[:, 1]
test_prob = model.predict_proba(X_test)[:, 1]

# Choose threshold using validation data only.
thresholds = [0.05, 0.08, 0.10, 0.12, 0.15,
              0.18, 0.20, 0.25, 0.30, 0.40, 0.50]

print("\nEXPERIMENT 03: THRESHOLD ANALYSIS")
print("Validation PR-AUC:",
      round(average_precision_score(y_val, val_prob), 4))

print("\nThreshold | Precision | Recall | F1")
for t in thresholds:
    pred = (val_prob >= t).astype(int)
    print(
        f"{t:9.2f} | "
        f"{precision_score(y_val, pred, zero_division=0):9.4f} | "
        f"{recall_score(y_val, pred, zero_division=0):6.4f} | "
        f"{f1_score(y_val, pred, zero_division=0):.4f}"
    )

# Evaluate preselected thresholds on untouched test set.
print("\nFINAL TEST THRESHOLD COMPARISON")
print("Threshold | Precision | Recall | F1")

for t in [0.08, 0.10, 0.12, 0.15, 0.20, 0.25]:
    pred = (test_prob >= t).astype(int)

    print(
        f"{t:9.2f} | "
        f"{precision_score(y_test, pred, zero_division=0):9.4f} | "
        f"{recall_score(y_test, pred, zero_division=0):6.4f} | "
        f"{f1_score(y_test, pred, zero_division=0):.4f}"
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, pred))

print("\nTest PR-AUC:",
      round(average_precision_score(y_test, test_prob), 4))
print("\nExperiment 03 completed.")
