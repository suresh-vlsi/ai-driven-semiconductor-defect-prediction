import os
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = os.path.expanduser("~/amd_research")
DATA = os.path.join(BASE, "data/raw/secom")
RESULTS = os.path.join(BASE, "results")

os.makedirs(RESULTS, exist_ok=True)

print("=" * 70)
print("EXPERIMENT 09: NESTED CROSS-VALIDATION")
print("=" * 70)

# --------------------------------------------------
# Load dataset
# --------------------------------------------------

X = np.loadtxt(os.path.join(DATA, "secom.data"))
labels = np.loadtxt(
    os.path.join(DATA, "secom_labels.data"),
    usecols=[0]
)
y = (labels == 1).astype(int)

print("Dataset:", X.shape)
print("PASS:", np.sum(y == 0))
print("FAIL:", np.sum(y == 1))

# --------------------------------------------------
# Nested CV configuration
# --------------------------------------------------

outer_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

CONFIGS = ["top200", "consensus80", "consensus100"]

pr_results = {c: [] for c in CONFIGS}
roc_results = {c: [] for c in CONFIGS}
feature_results = {c: [] for c in CONFIGS}

# --------------------------------------------------
# Outer CV
# --------------------------------------------------

for outer_fold, (train_idx, test_idx) in enumerate(
    outer_cv.split(X, y), 1
):

    print("\n" + "=" * 60)
    print(f"OUTER FOLD {outer_fold}/5")
    print("=" * 60)

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Fit outer preprocessing only on outer training data
    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    variance = VarianceThreshold(threshold=1e-12)

    X_train_var = variance.fit_transform(X_train_imp)
    X_test_var = variance.transform(X_test_imp)

    valid_original_indices = np.where(
        variance.get_support()
    )[0]

    # --------------------------------------------------
    # Configuration A: Top 200 features
    # --------------------------------------------------

    mi_scores = mutual_info_classif(
        X_train_var,
        y_train,
        random_state=42
    )

    mi_scores = np.nan_to_num(
        mi_scores, nan=0.0, posinf=0.0, neginf=0.0
    )

    top_positions = np.argsort(mi_scores)[-200:]

    selected_top200 = valid_original_indices[top_positions]

    # --------------------------------------------------
    # Inner CV: Determine sensor stability
    # --------------------------------------------------

    print("\nRunning inner feature-stability analysis...")

    inner_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=100 + outer_fold
    )

    selection_frequency = np.zeros(X.shape[1], dtype=int)

    for inner_fold, (inner_train_idx, inner_val_idx) in enumerate(
        inner_cv.split(X_train, y_train), 1
    ):

        Xi = X_train[inner_train_idx]
        yi = y_train[inner_train_idx]

        inner_imputer = SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )

        Xi_imp = inner_imputer.fit_transform(Xi)

        inner_variance = VarianceThreshold(
            threshold=1e-12
        )

        Xi_var = inner_variance.fit_transform(Xi_imp)

        inner_original_indices = np.where(
            inner_variance.get_support()
        )[0]

        scores = mutual_info_classif(
            Xi_var,
            yi,
            random_state=42
        )

        scores = np.nan_to_num(
            scores, nan=0.0, posinf=0.0, neginf=0.0
        )

        top_positions = np.argsort(scores)[-200:]

        selected_indices = inner_original_indices[
            top_positions
        ]

        selection_frequency[selected_indices] += 1

        print(
            f"Inner fold {inner_fold}/5: "
            f"{len(selected_indices)} sensors selected"
        )

    stable80 = np.where(selection_frequency >= 4)[0]
    stable100 = np.where(selection_frequency == 5)[0]

    # Keep only sensors valid in the complete outer training set
    stable80 = np.intersect1d(
        stable80, valid_original_indices
    )

    stable100 = np.intersect1d(
        stable100, valid_original_indices
    )

    selected_groups = {
        "top200": selected_top200,
        "consensus80": stable80,
        "consensus100": stable100
    }

    print("\nSelected feature counts:")
    for name, indices in selected_groups.items():
        print(f"{name:15s}: {len(indices)}")

    # --------------------------------------------------
    # Train and evaluate each configuration
    # --------------------------------------------------

    for config in CONFIGS:

        selected_indices = selected_groups[config]

        positions = np.searchsorted(
            valid_original_indices,
            selected_indices
        )

        Xtr = X_train_var[:, positions]
        Xte = X_test_var[:, positions]

        model = ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42 + outer_fold,
            n_jobs=-1
        )

        model.fit(Xtr, y_train)

        probabilities = model.predict_proba(Xte)[:, 1]

        pr = average_precision_score(
            y_test, probabilities
        )

        roc = roc_auc_score(
            y_test, probabilities
        )

        pr_results[config].append(pr)
        roc_results[config].append(roc)
        feature_results[config].append(len(selected_indices))

        print(
            f"{config:15s} | "
            f"Features={len(selected_indices):3d} | "
            f"PR-AUC={pr:.4f} | "
            f"ROC-AUC={roc:.4f}"
        )

# --------------------------------------------------
# Final summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("EXPERIMENT 09: FINAL NESTED CV COMPARISON")
print("=" * 70)

for config in CONFIGS:

    pr = np.array(pr_results[config])
    roc = np.array(roc_results[config])
    features = np.array(feature_results[config])

    print(f"\n{config.upper()}")
    print(f"Mean features: {features.mean():.1f}")
    print(f"Mean PR-AUC:   {pr.mean():.4f}")
    print(f"Std PR-AUC:    {pr.std(ddof=1):.4f}")
    print(f"Mean ROC-AUC:  {roc.mean():.4f}")
    print(f"Std ROC-AUC:   {roc.std(ddof=1):.4f}")

# --------------------------------------------------
# Save results
# --------------------------------------------------

save_data = {}

for config in CONFIGS:
    save_data[f"{config}_pr_auc"] = np.array(
        pr_results[config]
    )
    save_data[f"{config}_roc_auc"] = np.array(
        roc_results[config]
    )
    save_data[f"{config}_feature_count"] = np.array(
        feature_results[config]
    )

output = os.path.join(
    RESULTS,
    "experiment09_nested_cv.npz"
)

np.savez_compressed(output, **save_data)

print("\nResults saved:", output)
print("EXPERIMENT 09 COMPLETED")
