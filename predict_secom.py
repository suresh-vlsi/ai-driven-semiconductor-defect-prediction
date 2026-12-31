import argparse
import os
import joblib
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")


def load_input(path, has_header=False):
    if path.lower().endswith(".csv"):
        data = pd.read_csv(path, header=0 if has_header else None)
        X = data.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    else:
        X = np.loadtxt(path, skiprows=1 if has_header else 0)

    if X.ndim == 1:
        X = X.reshape(1, -1)

    if X.shape[1] != 590:
        raise ValueError(
            f"Expected 590 raw sensor columns; received {X.shape[1]}."
        )

    if np.isinf(X).any():
        raise ValueError("Input contains infinite values.")

    return X


def predict(model_name, X):
    path = os.path.join(
        MODELS, f"secom_{model_name.lower()}_final.joblib"
    )
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    artifact = joblib.load(path)

    X_imp = artifact["imputer"].transform(X)
    X_var = artifact["variance_filter"].transform(X_imp)

    valid = np.flatnonzero(
        artifact["variance_filter"].get_support()
    )
    sensors = np.asarray(
        artifact["selected_original_sensor_indices"], dtype=int
    )
    positions = np.searchsorted(valid, sensors)

    if not np.array_equal(valid[positions], sensors):
        raise ValueError("Saved sensor mapping is inconsistent.")

    X_selected = X_var[:, positions]
    probabilities = artifact["model"].predict_proba(X_selected)[:, 1]
    predictions = (
        probabilities >= artifact["threshold"]
    ).astype(int)

    return probabilities, predictions, artifact["threshold"]


def main():
    parser = argparse.ArgumentParser(
        description="Predict semiconductor defects using trained SECOM models."
    )
    parser.add_argument("--input", required=True, help="Input CSV or whitespace-delimited sensor file")
    parser.add_argument(
        "--model", choices=["top200", "consensus80", "both"],
        default="both"
    )
    parser.add_argument("--output", default="secom_predictions.csv")
    parser.add_argument(
        "--has-header", action="store_true",
        help="Skip the first row of the input file."
    )
    args = parser.parse_args()

    X = load_input(args.input, args.has_header)
    print("Input samples:", X.shape[0])
    print("Raw sensor features:", X.shape[1])

    models = (
        ["Top200", "Consensus80"]
        if args.model == "both"
        else [args.model.title()]
    )

    output = pd.DataFrame({
        "sample_index": np.arange(len(X))
    })

    for name in models:
        probabilities, predictions, threshold = predict(name, X)

        prefix = name.lower()
        output[f"{prefix}_fail_probability"] = probabilities
        output[f"{prefix}_prediction"] = np.where(
            predictions == 1, "FAIL", "PASS"
        )

        print(f"\n{name}")
        print("Threshold:", threshold)
        print("Predicted PASS:", int((predictions == 0).sum()))
        print("Predicted FAIL:", int((predictions == 1).sum()))

    output.to_csv(args.output, index=False)
    print("\nPredictions saved to:", os.path.abspath(args.output))


if __name__ == "__main__":
    main()
