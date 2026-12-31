import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, mutual_info_classif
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
print("EXPERIMENT 17: REDUNDANCY-AWARE SENSOR SELECTION")
print("=" * 70)

X = np.loadtxt(os.path.join(DATA, "secom.data"))
labels = np.loadtxt(
    os.path.join(DATA, "secom_labels.data"),
    usecols=[0]
)
y = (labels == 1).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

variance = VarianceThreshold(threshold=0.0)
X_train = variance.fit_transform(X_train)
X_test = variance.transform(X_test)

original_indices = np.where(variance.get_support())[0]

# Top 200 selected only on training data
selector = SelectKBest(
    score_func=mutual_info_classif,
    k=200
)

X_train_200 = selector.fit_transform(X_train, y_train)
X_test_200 = selector.transform(X_test)

top200_indices = original_indices[selector.get_support()]

# Consensus sensor indices from previous experiments
consensus80 = np.array([
    41, 65, 127, 130, 132, 288, 331,
    416, 477, 541, 570, 571, 573, 575
])

# Map original indices to columns after variance filtering
def extract_sensors(sensor_indices):
    positions = [
        np.where(original_indices == sensor)[0][0]
        for sensor in sensor_indices
    ]

    return X_train[:, positions], X_test[:, positions]

# Four controlled configurations
configurations = {
    "Top200": top200_indices,
    "Consensus80": consensus80,
    "Consensus_without_573": consensus80[consensus80 != 573],
    "Consensus_without_575": consensus80[consensus80 != 575],
}

results = []

for name, sensors in configurations.items():

    print("\nEvaluating:", name)

    Xtr, Xte = extract_sensors(sensors)

    model = ExtraTreesClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(Xtr, y_train)

    prob = model.predict_proba(Xte)[:, 1]

    # Fixed threshold for controlled comparison
    pred = (prob >= 0.15).astype(int)

    row = {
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

    results.append(row)

    print(
        f"Sensors={row['sensor_count']} | "
        f"PR-AUC={row['PR_AUC']:.4f} | "
        f"ROC-AUC={row['ROC_AUC']:.4f} | "
        f"Precision={row['precision']:.4f} | "
        f"Recall={row['recall']:.4f} | "
        f"F1={row['F1']:.4f}"
    )

df = pd.DataFrame(results)

csv_path = os.path.join(
    RESULTS, "experiment17_redundancy_comparison.csv"
)

df.to_csv(csv_path, index=False)

print("\nFINAL COMPARISON")
print(df.to_string(index=False))

print("\nSaved:", csv_path)
print("EXPERIMENT 17 COMPLETED")
