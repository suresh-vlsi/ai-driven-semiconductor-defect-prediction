import os
import json
import joblib
import hashlib
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold

BASE = os.path.expanduser("~/research_restore/amd_research")
DATA = os.path.join(BASE, "data/raw/secom")
RESULTS = os.path.join(BASE, "results")
MODELS = os.path.join(BASE, "models")

os.makedirs(MODELS, exist_ok=True)

X = np.loadtxt(os.path.join(DATA, "secom.data"))
labels = np.loadtxt(
    os.path.join(DATA, "secom_labels.data"), usecols=[0]
)
y = (labels == 1).astype(int)

print("EXPERIMENT 24: FINAL MODEL TRAINING")
print("Dataset:", X.shape)

# Fit final preprocessing on all available development data.
imputer = SimpleImputer(strategy="median", keep_empty_features=True)
X_imp = imputer.fit_transform(X)

variance = VarianceThreshold(1e-12)
X_var = variance.fit_transform(X_imp)
valid = np.flatnonzero(variance.get_support())

# Top-200 features from full development dataset.
mi = mutual_info_classif(X_var, y, random_state=42)
mi = np.nan_to_num(mi, nan=0.0, posinf=0.0, neginf=0.0)
top200 = valid[np.argsort(mi)[-200:]]

# Consensus selection: independently preprocess each fold.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
frequency = np.zeros(X.shape[1], dtype=int)

for train_idx, _ in cv.split(X, y):
    Xi_raw = X[train_idx]
    yi = y[train_idx]

    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    Xi = imp.fit_transform(Xi_raw)

    vt = VarianceThreshold(1e-12)
    Xi = vt.fit_transform(Xi)
    original = np.flatnonzero(vt.get_support())

    scores = mutual_info_classif(Xi, yi, random_state=42)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    chosen = original[np.argsort(scores)[-200:]]
    frequency[chosen] += 1

consensus80 = np.flatnonzero(frequency >= 4)
consensus80 = np.intersect1d(consensus80, valid)

# Thresholds are medians of the validation-selected thresholds
# from Experiment 22. They are not independently calibrated.
import pandas as pd
cv_results = pd.read_csv(
    os.path.join(RESULTS, "experiment22_strict_nested_cv.csv")
)

artifacts = {}

for name, sensors in [
    ("Top200", top200),
    ("Consensus80", consensus80)
]:
    positions = np.searchsorted(valid, sensors)

    model = ExtraTreesClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_var[:, positions], y)

    threshold = float(
        cv_results.loc[
            cv_results.configuration == name, "threshold"
        ].median()
    )

    artifact = {
        "name": name,
        "imputer": imputer,
        "variance_filter": variance,
        "selected_original_sensor_indices": sensors,
        "model": model,
        "threshold": threshold,
        "feature_count": int(len(sensors)),
        "training_samples": int(len(y)),
        "positive_samples": int(y.sum()),
        "negative_samples": int((y == 0).sum())
    }

    filename = f"secom_{name.lower()}_final.joblib"
    path = os.path.join(MODELS, filename)
    joblib.dump(artifact, path)

    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()

    artifacts[name] = {
        "file": filename,
        "sha256": digest,
        "features": int(len(sensors)),
        "threshold": threshold,
        "sensor_indices": sensors.tolist()
    }

    print(f"\n{name}")
    print("Features:", len(sensors))
    print("Threshold:", threshold)
    print("Saved:", path)
    print("SHA256:", digest)

manifest = {
    "experiment": 24,
    "title": "Final full-development-data model artifacts",
    "dataset": "UCI SECOM",
    "samples": int(len(y)),
    "features_original": int(X.shape[1]),
    "models": artifacts,
    "warning": (
        "These models were fitted on all available SECOM development "
        "data. Their training predictions are not an unbiased test. "
        "Thresholds are medians of Experiment 22 validation thresholds. "
        "Independent external validation remains outstanding."
    )
}

manifest_path = os.path.join(RESULTS, "experiment24_model_manifest.json")
with open(manifest_path, "w") as f:
    json.dump(manifest, f, indent=2)

print("\nManifest:", manifest_path)
print("\nEXPERIMENT 24 COMPLETED")
