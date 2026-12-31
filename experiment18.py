import os
import numpy as np
import pandas as pd

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

BASE = os.path.expanduser("~/amd_research")
DATA = os.path.join(BASE, "data/raw/secom")
RESULTS = os.path.join(BASE, "results")

os.makedirs(RESULTS, exist_ok=True)

print("=" * 70)
print("EXPERIMENT 18: REPEATED VALIDATION OF SENSOR REDUCTION")
print("=" * 70)

X = np.loadtxt(os.path.join(DATA, "secom.data"))

labels = np.loadtxt(
    os.path.join(DATA, "secom_labels.data"),
    usecols=[0]
)

y = (labels == 1).astype(int)

consensus80 = np.array([
    41, 65, 127, 130, 132, 288, 331,
    416, 477, 541, 570, 571, 573, 575
])

configurations = {
    "Consensus80": consensus80,
    "Without_573": consensus80[consensus80 != 573],
    "Without_575": consensus80[consensus80 != 575]
}

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

records = []

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y), start=1
):

    print(f"\nOuter fold {fold}/15")

    X_train_raw = X[train_idx]
    X_test_raw = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    # Fit preprocessing only on training partition
    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train_raw)
    X_test = imputer.transform(X_test_raw)

    variance = VarianceThreshold(threshold=0.0)

    X_train = variance.fit_transform(X_train)
    X_test = variance.transform(X_test)

    available = np.where(variance.get_support())[0]

    for name, sensors in configurations.items():

        if not np.all(np.isin(sensors, available)):
            print(name, "contains unavailable sensors; skipped")
            continue

        positions = np.array([
            np.where(available == sensor)[0][0]
            for sensor in sensors
        ])

        Xtr = X_train[:, positions]
        Xte = X_test[:, positions]

        model = ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42 + fold,
            n_jobs=-1
        )

        model.fit(Xtr, y_train)

        prob = model.predict_proba(Xte)[:, 1]
        pred = (prob >= 0.15).astype(int)

        row = {
            "fold": fold,
            "configuration": name,
            "sensor_count": len(sensors),
            "PR_AUC": average_precision_score(y_test, prob),
            "ROC_AUC": roc_auc_score(y_test, prob),
            "precision": precision_score(
                y_test, pred, zero_division=0
            ),
            "recall": recall_score(
                y_test, pred, zero_division=0
            ),
            "F1": f1_score(
                y_test, pred, zero_division=0
            )
        }

        records.append(row)

        print(
            f"{name:15s} "
            f"PR-AUC={row['PR_AUC']:.4f} "
            f"ROC-AUC={row['ROC_AUC']:.4f} "
            f"Recall={row['recall']:.4f} "
            f"F1={row['F1']:.4f}"
        )

df = pd.DataFrame(records)

csv_path = os.path.join(
    RESULTS, "experiment18_repeated_sensor_reduction.csv"
)

df.to_csv(csv_path, index=False)

metrics = ["PR_AUC", "ROC_AUC", "precision", "recall", "F1"]

print("\n" + "=" * 70)
print("EXPERIMENT 18 FINAL SUMMARY")
print("=" * 70)

summary = df.groupby("configuration")[metrics].agg(["mean", "std"])

print(summary.to_string())

print("\nSaved:", csv_path)

print(
    "\nNOTE: The 15 repeated CV evaluations overlap; "
    "standard deviations are descriptive, not independent-sample confidence intervals."
)

print("\nEXPERIMENT 18 COMPLETED")
