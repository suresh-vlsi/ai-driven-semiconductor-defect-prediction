import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, mutual_info_classif
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = os.path.expanduser("~/amd_research")
DATA = os.path.join(BASE, "data/raw/secom")
RESULTS = os.path.join(BASE, "results")

os.makedirs(RESULTS, exist_ok=True)

print("=" * 70)
print("EXPERIMENT 15: EXPLAINABLE AI AND SENSOR IMPORTANCE")
print("=" * 70)

# --------------------------------------------------
# 1. Load SECOM data
# --------------------------------------------------
X = np.loadtxt(os.path.join(DATA, "secom.data"))
labels = np.loadtxt(
    os.path.join(DATA, "secom_labels.data"),
    usecols=[0]
)

y = (labels == 1).astype(int)

print("\nDataset:", X.shape)
print("Failures:", int(y.sum()))
print("Pass samples:", int((y == 0).sum()))

# --------------------------------------------------
# 2. Stratified train/test split
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# --------------------------------------------------
# 3. Preprocessing - training data only
# --------------------------------------------------
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

variance = VarianceThreshold(threshold=0.0)
X_train = variance.fit_transform(X_train)
X_test = variance.transform(X_test)

original_indices = np.where(variance.get_support())[0]

# --------------------------------------------------
# 4. Select top 200 features using mutual information
# --------------------------------------------------
selector = SelectKBest(
    score_func=mutual_info_classif,
    k=min(200, X_train.shape[1])
)

X_train = selector.fit_transform(X_train, y_train)
X_test = selector.transform(X_test)

selected_indices = original_indices[selector.get_support()]

print("\nSelected features:", len(selected_indices))

# --------------------------------------------------
# 5. Train Extra Trees
# --------------------------------------------------
model = ExtraTreesClassifier(
    n_estimators=300,
    max_features="sqrt",
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Extra Trees...")
model.fit(X_train, y_train)

prob = model.predict_proba(X_test)[:, 1]

print("\nHeld-out performance")
print("PR-AUC :", round(average_precision_score(y_test, prob), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, prob), 4))

# --------------------------------------------------
# 6. Permutation importance
# --------------------------------------------------
print("\nCalculating permutation importance...")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="average_precision",
    n_repeats=20,
    random_state=42,
    n_jobs=-1
)

mean_importance = importance.importances_mean
std_importance = importance.importances_std

order = np.argsort(mean_importance)[::-1]

ranked_sensors = selected_indices[order]
ranked_mean = mean_importance[order]
ranked_std = std_importance[order]

# --------------------------------------------------
# 7. Save complete ranking
# --------------------------------------------------
df = pd.DataFrame({
    "sensor_index": ranked_sensors,
    "permutation_importance_mean": ranked_mean,
    "permutation_importance_std": ranked_std
})

csv_path = os.path.join(RESULTS, "experiment15_sensor_importance.csv")
df.to_csv(csv_path, index=False)

print("\nTOP 20 IMPORTANT SENSORS")
print(df.head(20).to_string(index=False))

# --------------------------------------------------
# 8. Visualize top 20
# --------------------------------------------------
top_n = 20

plt.figure(figsize=(12, 8))

plt.barh(
    [f"Sensor {i}" for i in ranked_sensors[:top_n]][::-1],
    ranked_mean[:top_n][::-1],
    xerr=ranked_std[:top_n][::-1]
)

plt.xlabel("Permutation importance (PR-AUC decrease)")
plt.ylabel("Original SECOM sensor index")
plt.title("Top 20 SECOM Sensor Importance — Extra Trees")
plt.tight_layout()

plot_path = os.path.join(
    RESULTS, "experiment15_top20_sensor_importance.png"
)

plt.savefig(plot_path, dpi=300)
plt.close()

# --------------------------------------------------
# 9. Compare with consensus sensors
# --------------------------------------------------
consensus80 = np.array([
    41, 65, 127, 130, 132, 288, 331,
    416, 477, 541, 570, 571, 573, 575
])

top20_set = set(ranked_sensors[:20].tolist())
consensus_set = set(consensus80.tolist())

overlap = sorted(top20_set.intersection(consensus_set))

print("\nConsensus sensor comparison")
print("Consensus sensors:", len(consensus_set))
print("Top-20 permutation sensors:", len(top20_set))
print("Overlap:", overlap)
print("Overlap count:", len(overlap))

# --------------------------------------------------
# 10. Save machine-readable results
# --------------------------------------------------
np.savez_compressed(
    os.path.join(RESULTS, "experiment15_sensor_importance.npz"),
    ranked_sensors=ranked_sensors,
    importance_mean=ranked_mean,
    importance_std=ranked_std,
    selected_indices=selected_indices,
    consensus80=consensus80,
    overlap=np.array(overlap)
)

print("\nSaved:")
print(csv_path)
print(plot_path)

print("\nEXPERIMENT 15 COMPLETED")
