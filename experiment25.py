import os
import json
import hashlib
import joblib
import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/research_restore/amd_research")
DATA = os.path.join(BASE, "data/raw/secom")
MODELS = os.path.join(BASE, "models")
RESULTS = os.path.join(BASE, "results")

X = np.loadtxt(os.path.join(DATA, "secom.data"))

with open(os.path.join(RESULTS, "experiment24_model_manifest.json")) as f:
    manifest = json.load(f)

print("EXPERIMENT 25: ARTIFACT INTEGRITY AND INFERENCE TEST")
print("Input shape:", X.shape)

all_results = []

for name in ["Top200", "Consensus80"]:
    filename = f"secom_{name.lower()}_final.joblib"
    path = os.path.join(MODELS, filename)

    with open(path, "rb") as f:
        actual_hash = hashlib.sha256(f.read()).hexdigest()

    expected_hash = manifest["models"][name]["sha256"]
    assert actual_hash == expected_hash, f"{name}: SHA256 mismatch"

    artifact = joblib.load(path)

    imputer = artifact["imputer"]
    variance = artifact["variance_filter"]
    sensors = np.asarray(
        artifact["selected_original_sensor_indices"], dtype=int
    )

    X_imp = imputer.transform(X)
    X_var = variance.transform(X_imp)

    valid = np.flatnonzero(variance.get_support())
    positions = np.searchsorted(valid, sensors)

    assert np.all(positions < len(valid))
    assert np.array_equal(valid[positions], sensors)

    X_selected = X_var[:, positions]

    assert X_selected.shape[1] == artifact["feature_count"]
    assert X_selected.shape[0] == X.shape[0]

    probabilities = artifact["model"].predict_proba(X_selected)[:, 1]
    predictions = (probabilities >= artifact["threshold"]).astype(int)

    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    print(f"\n{name}")
    print("SHA256: PASS")
    print("Selected input shape:", X_selected.shape)
    print("Probability range:",
          round(float(probabilities.min()), 6),
          "to", round(float(probabilities.max()), 6))
    print("Threshold:", artifact["threshold"])
    print("Predicted PASS:", int((predictions == 0).sum()))
    print("Predicted FAIL:", int((predictions == 1).sum()))
    print("Inference: PASS")

    for i, (prob, pred) in enumerate(zip(probabilities, predictions)):
        all_results.append({
            "model": name,
            "sample_index": i,
            "predicted_fail_probability": float(prob),
            "predicted_class": int(pred),
            "threshold": float(artifact["threshold"])
        })

output = os.path.join(RESULTS, "experiment25_inference_smoke_test.csv")
pd.DataFrame(all_results).to_csv(output, index=False)

print("\nSaved:", output)
print("\nEXPERIMENT 25 COMPLETED")
