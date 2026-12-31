import os
import numpy as np
from collections import Counter

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import RepeatedStratifiedKFold

BASE = os.path.expanduser("~/amd_research")
DATA = os.path.join(BASE, "data/raw/secom")
RESULTS = os.path.join(BASE, "results")

os.makedirs(RESULTS, exist_ok=True)

print("=" * 65)
print("EXPERIMENT 07: FEATURE SELECTION STABILITY ANALYSIS")
print("=" * 65)

# Load dataset
X = np.loadtxt(os.path.join(DATA, "secom.data"))
labels = np.loadtxt(os.path.join(DATA, "secom_labels.data"), usecols=[0])

y = (labels == 1).astype(int)

print("Dataset:", X.shape)
print("Failure samples:", np.sum(y == 1))

# Repeated stratified CV
cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

feature_counts = [50, 100, 200]
stability = {}

for k in feature_counts:

    print(f"\nAnalyzing top {k} features")

    selection_counts = Counter()

    for run, (train_idx, val_idx) in enumerate(cv.split(X, y), 1):

        X_train = X[train_idx]
        y_train = y[train_idx]

        # Fit preprocessing only on training data
        imputer = SimpleImputer(strategy="median")
        X_imp = imputer.fit_transform(X_train)

        variance = VarianceThreshold(threshold=1e-12)
        X_var = variance.fit_transform(X_imp)

        original_indices = np.where(variance.get_support())[0]

        selector = SelectKBest(
            score_func=lambda X, y: mutual_info_classif(
                X, y, random_state=42
            ),
            k=k
        )

        selector.fit(X_var, y_train)

        selected_indices = original_indices[
            selector.get_support()
        ]

        selection_counts.update(selected_indices.tolist())

        print(
            f"Run {run:02d}/15 | "
            f"Selected {len(selected_indices)} sensors"
        )

    stability[k] = selection_counts

    ranked = selection_counts.most_common()

    print(f"\nTop 10 stable sensors for k={k}:")

    for sensor, count in ranked[:10]:
        print(
            f"Sensor {sensor:3d} | "
            f"Selected {count:2d}/15 folds | "
            f"Frequency {count/15*100:5.1f}%"
        )

# Save detailed results
output = os.path.join(
    RESULTS,
    "experiment07_feature_stability.npz"
)

save_data = {
    "feature_counts": np.array(feature_counts)
}

for k in feature_counts:
    frequencies = np.zeros(X.shape[1], dtype=int)

    for sensor, count in stability[k].items():
        frequencies[sensor] = count

    save_data[f"selection_frequency_{k}"] = frequencies

np.savez_compressed(output, **save_data)

print("\n" + "=" * 65)
print("EXPERIMENT 07 COMPLETED")
print("Saved:", output)
print("=" * 65)
