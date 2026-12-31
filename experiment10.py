import os
import numpy as np

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = os.path.expanduser("~/amd_research")
DATA = os.path.join(BASE, "data/raw/secom")
RESULTS = os.path.join(BASE, "results")

os.makedirs(RESULTS, exist_ok=True)

X = np.loadtxt(os.path.join(DATA, "secom.data"))
labels = np.loadtxt(
    os.path.join(DATA, "secom_labels.data"),
    usecols=[0]
)
y = (labels == 1).astype(int)

CONFIGS = ["top200", "consensus80", "consensus100"]

pr_results = {c: [] for c in CONFIGS}
roc_results = {c: [] for c in CONFIGS}
feature_results = {c: [] for c in CONFIGS}

outer_cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

print("=" * 70)
print("EXPERIMENT 10: REPEATED NESTED CROSS-VALIDATION")
print("=" * 70)

for outer_run, (train_idx, test_idx) in enumerate(
    outer_cv.split(X, y), 1
):

    print(f"\nOUTER RUN {outer_run}/15")

    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    # Outer training preprocessing
    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )
    Xtr_imp = imputer.fit_transform(X_train)
    Xte_imp = imputer.transform(X_test)

    variance = VarianceThreshold(1e-12)
    Xtr = variance.fit_transform(Xtr_imp)
    Xte = variance.transform(Xte_imp)

    valid_indices = np.where(variance.get_support())[0]

    # Top 200 baseline, selected only from outer training data
    scores = mutual_info_classif(
        Xtr, y_train, random_state=42
    )
    scores = np.nan_to_num(scores, nan=0.0)

    top_positions = np.argsort(scores)[-200:]
    top200 = valid_indices[top_positions]

    # Inner feature stability
    inner_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=100 + outer_run
    )

    frequency = np.zeros(X.shape[1], dtype=int)

    for inner_train, inner_val in inner_cv.split(
        X_train, y_train
    ):
        Xi = X_train[inner_train]
        yi = y_train[inner_train]

        inner_imputer = SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )
        Xi = inner_imputer.fit_transform(Xi)

        inner_variance = VarianceThreshold(1e-12)
        Xi = inner_variance.fit_transform(Xi)

        original = np.where(
            inner_variance.get_support()
        )[0]

        mi = mutual_info_classif(
            Xi, yi, random_state=42
        )
        mi = np.nan_to_num(mi, nan=0.0)

        selected = original[np.argsort(mi)[-200:]]
        frequency[selected] += 1

    stable80 = np.where(frequency >= 4)[0]
    stable100 = np.where(frequency == 5)[0]

    stable80 = np.intersect1d(stable80, valid_indices)
    stable100 = np.intersect1d(stable100, valid_indices)

    groups = {
        "top200": top200,
        "consensus80": stable80,
        "consensus100": stable100
    }

    for config, selected in groups.items():

        positions = np.searchsorted(valid_indices, selected)

        model = ExtraTreesClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42 + outer_run,
            n_jobs=-1
        )

        model.fit(Xtr[:, positions], y_train)

        prob = model.predict_proba(
            Xte[:, positions]
        )[:, 1]

        pr = average_precision_score(y_test, prob)
        roc = roc_auc_score(y_test, prob)

        pr_results[config].append(pr)
        roc_results[config].append(roc)
        feature_results[config].append(len(selected))

        print(
            f"{config:15s} | Features={len(selected):3d} | "
            f"PR-AUC={pr:.4f} | ROC-AUC={roc:.4f}"
        )

print("\n" + "=" * 70)
print("EXPERIMENT 10: FINAL RESULTS")
print("=" * 70)

for config in CONFIGS:
    pr = np.array(pr_results[config])
    roc = np.array(roc_results[config])
    count = np.array(feature_results[config])

    print(f"\n{config.upper()}")
    print(f"Mean features: {count.mean():.1f}")
    print(f"PR-AUC: {pr.mean():.4f} +/- {pr.std(ddof=1):.4f}")
    print(f"ROC-AUC: {roc.mean():.4f} +/- {roc.std(ddof=1):.4f}")

output = os.path.join(
    RESULTS, "experiment10_repeated_nested_cv.npz"
)

save = {}

for config in CONFIGS:
    save[config + "_pr_auc"] = np.array(pr_results[config])
    save[config + "_roc_auc"] = np.array(roc_results[config])
    save[config + "_features"] = np.array(feature_results[config])

np.savez_compressed(output, **save)

print("\nSaved:", output)
print("EXPERIMENT 10 COMPLETED")
